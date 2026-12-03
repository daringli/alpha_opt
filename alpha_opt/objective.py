import time
import os
import subprocess
import json

import numpy as np

from simsopt._core import ObjectiveFailure
from simsopt.mhd.vmec_diagnostics import vmec_compute_geometry, vmec_splines


class RawObjective:
    """
    Abstract base class for wrapper that takes a bash script to be run with subprocess in order to evaluate one or several objectives.
    
    Should implement the following methods:
    - post_processing(self) -> result_dict
    - post_processing_failure(self) -> result_dict
    - post_processing_timeout(self) -> result_dict

    where "result_dict" is a dictionary where the key-values are the name of computer objectives and their values.
    [FOR NOW: assume values are scalars. Generalize if needed?]

    `post_processing` is intended to be a method that reads the output files produced by the bash script and populate and return a dictionary with relevant outputs. 
    `post_processing_failure` is run if the call returns a non-zero exit code, i.e. the process failed.
    `post_processing_timeout` is similar, but run if the evaluation of the bash script times out. Probably, this should be treated as an objective failure but there may be relevant outputs from an aborted run.

    Usage of compute resources: not certain what happens if an MPI4py using script calls subprocess.
    Will it try to run with all the cores of the node?

    """
    
    def __init__(self, bash_script, timeout=600, directory = '.'):
        """
        Arguments:
        - bash_script : filename of script to run.
        - timeout [seconds] : time limit after which to consider the objective evaluation to have failed
        - directory : optional directory where the script and outputs are located

        """
        self.bash_script = bash_script
        self.timeout = timeout
        self.directory = directory


    def __call__(self):
        """
        Run the supplied bash script through subprocess.
        TODO: what happens if MPI process called?
        """

        # attempt at copying bound GPUs etc
        env = os.environ.copy()
        try:
            subprocess.run(self.directory + '/' + self.bash_script, timeout=self.timeout, check=True, env=env)
        except subprocess.TimeoutExpired:
            ret = self.post_processing_timeout()
        except subprocess.CalledProcessError:
            ret = self.post_processing_failure()
        else:
            ret = self.post_processing()
        return ret
        
    def post_processing(self):
        raise NotImplementedError("post_processing not implemented")

    def post_processing_failure(self):
        raise NotImplementedError("post_processing_failure not implemented")

    
    def post_processing_timeout(self):
        return self.post_processing_failure()

class RawObjectiveDictionary(RawObjective):
    """
    If the bash script writes a json file, we just read that json file and returns the resulting dictionary.
    Return an empty dictionary on failure or timeout.
    """
    
    def __init__(self, bash_script, dict_filename = None, timeout=600, directory = '.'):
        if dict_filename is None:
            self.dict_filename = bash_script.rsplit('.',1)[0] + '.json'
        else:
            self.dict_filename = dict_filename
        print(self.dict_filename)
        super().__init__(bash_script=bash_script, timeout=timeout, directory=directory)

    def post_processing(self):
        try:
            with open(self.dict_filename, 'r') as f:
                d = json.load(f)
        except FileNotFoundError:
            d = post_processing_failure()
        return d

    def post_processing_failure(self):
        d = {}
        return d
        
    
def compute_max_B(vmec):
    """Get the maximum |B| on the boundary of a vmec equilibrium."""
    theta_grid = np.linspace(0, 2 * np.pi, 64)
    phi_grid = np.linspace(0, 2 * np.pi / vmec.boundary.nfp, 65)
    geom_data = vmec_compute_geometry(vmec_splines(vmec), 1, theta_grid, phi_grid)
    return np.max(geom_data.modB)

def get_objective(
    vmec,
    surface,
    x_scale,
    raw_objective,
    fail_val=1000.0,
    save_convergence_history=True,
    max_B=12.0,
    max_B_iterations=0,
    toroidal_current_iterations=0,
    toroidal_current_model=None,
    phiedge=None,
):
    """
    If max_B_iterations is 0, the field strength will be controlled by the
    original value of phiedge, and max_B is not used. If max_B_iterations is >0,
    vmec will be run that many additional times with phiedge varied each time to try to
    match the target max_B.

    if phiedge is None, the previous value of phiedge will be used for the first
    vmec calculation. Otherwise, phiedge will be set to the provided value before the
    first vmec calculation. Setting phiedge is useful when doing finite
    differences to ensure that the objective is independent of the history of
    past evaluations.

    If toroidal_current_iterations > 0, toroidal_current_model must not be 'None' and will be used to
    calculate the toroidal current from the Vmec object. The VMEC calculation will be redone with this new current,
    and the current calculation + Vmec rerun will be repeated `toroidal_current_iterations` times.
    An example of a toroidal_current_model would be the Redl formula.
    TODO: unclear how this affects Bmax.
    """
    def objective(x):
        start_time = time.time()
        surface.x = x * x_scale
        surface2 = surface.to_RZFourier()
        # surface2.plot()

        with open("surface_parameters.txt", "a") as f_out:
            f_out.write(f"x = {[float(xj) for xj in x]}\n")
            f_out.write(f"x_scale = {[float(xj) for xj in x_scale]}\n")
            f_out.write(f"x_scaled = {[float(xj) for xj in surface.x]}\n")
            for name, value in zip(surface.local_dof_names, surface.x):
                f_out.write(f"{name:12}: {value}\n")
            f_out.write("\n")
            for name, value in zip(surface2.local_dof_names, surface2.x):
                f_out.write(f"{name:9}: {value}\n")

        if phiedge is not None:
            vmec.set('phiedge', phiedge)

        vmec.need_to_run_code = True
        # to zero the current
        #vmec.indata.pcurr_type= 'power_series'
                
        # This next line will be unnecessary once my PR to vmecpp is merged.
        # Handle the changed API for change_resolution
        new_surf = surface2.change_resolution(vmec.indata.mpol, vmec.indata.ntor)
        if new_surf is not None:
            surface2 = new_surf
            
        vmec.boundary = surface2
        vmec.set_indata()
        indata_json = vmec.indata.model_dump_json(indent=2)
        with open("input.vmec_new", "w") as f_indata:
            f_indata.write(indata_json)
        # vmec.write_input("input.vmec")
        failure = False
        vmec.wout = None  # Clear out old wout data, if any.

        # original_stdout_fd = os.dup(sys.stdout.fileno())
        vmec_start_time = time.time()
        try:
            # Redirect stdout to a file
            # with open('output.txt', 'w') as output_file:
            #     os.dup2(output_file.fileno(), sys.stdout.fileno())
            #     # Run the VMEC simulation
            #     vmec.run()
            vmec.run()
            for i in range(max_B_iterations):
                actual_max_B = compute_max_B(vmec)
                old_phiedge = vmec.get('phiedge')
                factor = max_B / actual_max_B
                new_phiedge = old_phiedge * factor
                print(f"Updating phiedge by a factor of {factor} from {old_phiedge} to {new_phiedge}")
                vmec.set('phiedge', new_phiedge)
                vmec.run()

            for i in range(toroidal_current_iterations):
                ac_aux_f, ac_aux_s = toroidal_current_model.toroidal_current(vmec)
                vmec.indata.pcurr_type = 'cubic_spline_ip'
                vmec.indata.ac_aux_f = ac_aux_f
                vmec.indata.ac_aux_s = ac_aux_s
                vmec.indata.curtor = np.trapz(ac_aux_f, ac_aux_s)
                vmec.set_indata()
                vmec.need_to_run_code = True
                vmec.run()
                #indata_json = vmec.indata.model_dump_json(indent=2)
                #with open("input.vmec_current" + str(i).zfill(2), "w") as f_indata:
                #    f_indata.write(indata_json)

        except ObjectiveFailure:
            # Some large value:
            failure = True
        
        vmec.set_indata()
        indata_json = vmec.indata.model_dump_json(indent=2)
        with open("input.vmec_tmp", "w") as f_indata:
            f_indata.write(indata_json)
        print("Time to run vmec:", time.time() - vmec_start_time)

        if failure:
            raw_dict = {}
        else:
            vmec.wout.save('wout_tmp.nc')
            raw_objective_start_time = time.time()
            raw_dict = raw_objective()
            print("Time to call raw_objective:", time.time() - raw_objective_start_time)
            if raw_dict == {}:
                print("Failure due to raw dict returning an empty dictionary")
                failure = True

        if False:
            # Write force residual history to HDF5 file
            with h5py.File(f"force_residual_history.h5", "w") as hdf:
                hdf.create_dataset("force_residual_r", data=vmec.wout.force_residual_r)
                hdf.attrs["description"] = "Force residual (r component) vs iteration"
                hdf.create_dataset("force_residual_z", data=vmec.wout.force_residual_z)
                hdf.attrs["description"] = "Force residual (z component) vs iteration"
                hdf.create_dataset(
                    "force_residual_lambda", data=vmec.wout.force_residual_lambda
                )
                hdf.attrs[
                    "description"
                ] = "Force residual (lambda component) vs iteration"

        if save_convergence_history and vmec.wout is not None:
            # vmec.wout may not be changed from None if VMEC failed before iterating.
            with open("force_residual_history.txt", "w") as f_out:
                f_out.write(
                    "# Iteration, Force residual r, Force residual z, Force residual lambda\n"
                )
                for iter_num, (fr_r, fr_z, fr_lam) in enumerate(
                    zip(
                        vmec.wout.force_residual_r,
                        vmec.wout.force_residual_z,
                        vmec.wout.force_residual_lambda,
                    )
                ):
                    f_out.write(f"{iter_num:4d} {fr_r:.6e} {fr_z:.6e} {fr_lam:.6e}\n")

        with open("results.txt", "a") as f_out:
            f_out.write(f"x = {[float(xj) for xj in x]}\n")
            for k in raw_dict:
                f_out.write(f"{k} = {raw_dict[k]}\n")
            f_out.write(f"failed: {failure}\n")
            f_out.write(f"time: {time.time() - start_time}\n")

        return raw_dict

    return objective
