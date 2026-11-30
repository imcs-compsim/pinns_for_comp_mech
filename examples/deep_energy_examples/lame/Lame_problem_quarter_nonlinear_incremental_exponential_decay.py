"""
Lame Pressure Problem Under Incremental Loading
==================================================

This example solves a two-dimensional Lamé pressure problem for a quarter
annulus under incrementally prescribed pressure with the Energy-based PINN
(EPINN).

It is modelled using a Neo-Hookean hyperelastic material under plane strain assumptions.
The quarter annulus is symmetric along the bottom and left boundaries, while pressure is
applied to the inner radius. The pressure is applied incrementally in load steps.
In each load step the model is trained using the Adam optimizer with an exponentially
decaying learning rate.

Results are exported as VTU files for post-processing and compared with the
provided FEM reference solutions, including Cartesian and polar stress fields.
Errors, timings, and loss information are also saved.
"""

import os
import time
from pathlib import Path

import deepxde as dde
import matplotlib.pyplot as plt
import numpy as np
import pyvista as pv
import torch
from deepxde import backend as bkd

from compsim_pinns.deep_energy.deep_pde import DeepEnergyPDE
from compsim_pinns.geometry.custom_geometry import GmshGeometryElementDeepEnergy
from compsim_pinns.geometry.geometry_utils import (
    polar_transformation_2d,
)
from compsim_pinns.geometry.gmsh_models import QuarterCirclewithHole
from compsim_pinns.hyperelasticity import hyperelasticity_utils
from compsim_pinns.hyperelasticity.hyperelasticity_utils import (
    cauchy_stress_2D,
    compute_elastic_properties,
    strain_energy_neo_hookean_2d,
)
from compsim_pinns.postprocess.custom_callbacks import (
    LossPlateauStopping,
    WeightsBiasPlateauStopping,
)
from compsim_pinns.vpinns.quad_rule import GaussQuadratureRule

# Set default float type to double precision for L-BFGS optimizer
dde.config.set_default_float("float64")

# Fix random seeds for reproducibility
seed = 17
np.random.seed(seed)
torch.manual_seed(seed)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(seed)

# Create a dictionary to store timing information
time_dict = {
    "meshing": [],
    "element_information": [],
    "setup": [],
    "relaxation_compiling": [],
    "relaxation_training": [],
    "simulation_compiling_adam": [],
    "simulation_training_adam": [],
    "simulation_compiling_lbfgs": [],
    "simulation_training_lbfgs": [],
    "simulation_prediction": [],
    "total": [],
}
time_dict["total"].append(time.time())
time_dict["meshing"].append(time.time())

# Geometry and mesh generation
center = [0, 0, 0]
inner_radius = 1
outer_radius = 2
gmsh_options = {"General.Terminal": 1}
quarter_circle_with_hole = QuarterCirclewithHole(
    center=center,
    inner_radius=inner_radius,
    outer_radius=outer_radius,
    mesh_size=0.1,
    gmsh_options=gmsh_options,
    transfinite=True,
    n_radial=25,
    n_angular=50,
)
gmsh_model = quarter_circle_with_hole.generateGmshModel(visualize_mesh=False)
time_dict["meshing"].append(time.time())
time_dict["element_information"].append(time.time())

# Set up quadrature rules for domain and boundary integration
domain_dimension = 2
boundary_dimension = domain_dimension - 1
quad_rule = GaussQuadratureRule(
    rule_name="gauss_legendre", dimension=domain_dimension, ngp=2
)
coord_quadrature, weight_quadrature = quad_rule.generate()
quad_rule_boundary_integral = GaussQuadratureRule(
    rule_name="gauss_legendre", dimension=boundary_dimension, ngp=4
)
coord_quadrature_boundary, weight_quadrature_boundary = (
    quad_rule_boundary_integral.generate()
)


# Define BCs
def boundary_inner(x):
    """Check whether a point satisfies the `boundary_inner` boundary condition.

    Args:
        x: Input coordinates used to evaluate the function.

    Returns:
        bool: Result of the `boundary_inner` evaluation.
    """
    return np.isclose(np.linalg.norm(x - center[0:2], axis=-1), inner_radius)


boundary_selection_map = [
    {"boundary_function": boundary_inner, "tag": "boundary_inner"}
]

# Define EPINN geometry
revert_curve_list = ["curve_2"]
revert_normal_dir_list = [2, 2, 1, 2]
geom = GmshGeometryElementDeepEnergy(
    gmsh_model,
    dimension=domain_dimension,
    coord_quadrature=coord_quadrature,
    weight_quadrature=weight_quadrature,
    revert_curve_list=revert_curve_list,
    revert_normal_dir_list=revert_normal_dir_list,
    coord_quadrature_boundary=coord_quadrature_boundary,
    boundary_dim=boundary_dimension,
    weight_quadrature_boundary=weight_quadrature_boundary,
    boundary_selection_map=boundary_selection_map,
)
time_dict["element_information"].append(time.time())
time_dict["setup"].append(time.time())

# Set material parameters as global variables in elasticity_utils
hyperelasticity_utils.youngs_modulus = 200
hyperelasticity_utils.nu = 0.3
hyperelasticity_utils.stress_state = "plane_strain"
nu, lame, shear, youngs_modulus = compute_elastic_properties()


# Define the potential energy function for the EPINN
def potential_energy(
    X,
    inputs,
    outputs,
    beg_pde,
    beg_boundary,
    n_e,
    n_gp,
    n_e_boundary,
    n_gp_boundary,
    jacobian_t,
    global_element_weights_t,
    mapped_normal_boundary_t,
    jacobian_boundary_t,
    global_weights_boundary_t,
    boundary_selection_tag,
):
    """Compute potential energy for this example setup.

    Args:
        X: Input coordinates used by this callback.
        inputs: Value for inputs.
        outputs: Value for outputs.
        beg_pde: Value for beg pde.
        beg_boundary: Value for beg boundary.
        n_e: Value for n e.
        n_gp: Value for n gp.
        n_e_boundary: Value for n e boundary.
        n_gp_boundary: Value for n gp boundary.
        jacobian_t: Value for jacobian t.
        global_element_weights_t: Value for global element weights t.
        mapped_normal_boundary_t: Value for mapped normal boundary t.
        jacobian_boundary_t: Value for jacobian boundary t.
        global_weights_boundary_t: Value for global weights boundary t.
        boundary_selection_tag: Value for boundary selection tag.

    Returns:
        Any: Computed value returned by `potential_energy`.
    """
    # Internal energy
    internal_energy_density = strain_energy_neo_hookean_2d(inputs, outputs)[
        beg_pde:beg_boundary
    ]
    internal_energy = (
        global_element_weights_t[:, 0:1]
        * global_element_weights_t[:, 1:2]
        * internal_energy_density
        * jacobian_t
    )
    # External work
    cond = boundary_selection_tag["boundary_inner"]
    nx = mapped_normal_boundary_t[:, 0:1][cond]
    ny = mapped_normal_boundary_t[:, 1:2][cond]

    u_x = outputs[:, 0:1][beg_boundary:][cond]
    u_y = outputs[:, 1:2][beg_boundary:][cond]

    external_force_density = -current_pressure * nx * u_x - current_pressure * ny * u_y
    external_work = (
        global_weights_boundary_t[cond]
        * external_force_density
        * jacobian_boundary_t[cond]
    )

    return [internal_energy, -external_work]


# Create the data object for the EPINN
n_dummy = 1
data = DeepEnergyPDE(
    geom,
    potential_energy,
    [],
    num_domain=n_dummy,
    num_boundary=n_dummy,
    num_test=None,
    train_distribution="Sobol",
)


# Define the output transform
def output_transform(x, y):
    """Compute output transform for this example setup.

    Args:
        x: Input coordinates used to evaluate the function.
        y: Field values or model outputs associated with `x`.

    Returns:
        Any: Computed value returned by `output_transform`.
    """
    u = y[:, 0:1]
    v = y[:, 1:2]

    x_loc = x[:, 0:1]
    y_loc = x[:, 1:2]

    return bkd.concat([u * x_loc / youngs_modulus, v * y_loc / youngs_modulus], axis=1)


# Define the neural network architecture
# 2 inputs, 2 outputs for 2D: u_x, u_y
layer_size = [2] + [50] * 5 + [2]
activation = "tanh"
initializer = "Glorot uniform"
net = dde.maps.FNN(layer_size, activation, initializer)
net.apply_output_transform(output_transform)
model = dde.Model(data, net)

# Set the training parameters
steps = 1  # 10
max_pressure = 10
model_path = str(Path(__file__).parent)
simulation_case = f"Lame_problem_quarter_nonlinear_incremental_exponential_decay"
learning_rate_adam = 1e-3
learning_rate_total_decay = 1e-3
adam_iterations = 5000  # 50000
exponential_decay = learning_rate_total_decay ** (1 / 5000)
lbfgs_iterations = 0
relaxation_adam_iterations = 0  # avoid undefined variable in naming
relaxation_lbfgs_iterations = 0  # avoid undefined variable in naming
relaxation = False
earlystopping = False
earlystopping_choice = "weightsbiases"  # "loss" or "weightsbiases"
time_dict["setup"].append(time.time())

# Create error lists to store relative L2 errors
rel_l2_error_disp_nodal_integrated = []
rel_l2_error_stress_nodal_integrated = []
l2_iteration = []

# Define the early stopping callback
if earlystopping:
    if earlystopping_choice == "loss":
        early = LossPlateauStopping(patience=500, min_delta=1e-5)
    elif earlystopping_choice == "weightsbiases":
        early = WeightsBiasPlateauStopping(
            patience=500, min_delta=1e-4, norm_choice="fro"
        )
    else:
        raise ValueError("The specified stopping choice is not implemented or correct.")

# Optional relaxation step before incremental loading
if relaxation:
    time_dict["relaxation_compiling"].append(time.time())
    current_pressure = max_pressure / steps
    relaxation_adam_iterations = 1000
    print(f"\nTraining for a pressure of {current_pressure}.\n")
    model.compile("adam", lr=learning_rate_adam)
    time_dict["relaxation_compiling"].append(time.time())
    time_dict["relaxation_training"].append(time.time())
    losshistory, train_state = model.train(
        iterations=relaxation_adam_iterations, display_every=100
    )
    time_dict["relaxation_training"].append(time.time())

    time_dict["relaxation_compiling"].append(time.time())
    relaxation_lbfgs_iterations = 1000
    dde.optimizers.config.set_LBFGS_options(maxiter=relaxation_lbfgs_iterations)
    model.compile("L-BFGS")
    time_dict["relaxation_compiling"].append(time.time())
    time_dict["relaxation_training"].append(time.time())
    losshistory, train_state = model.train(display_every=1000)
    time_dict["relaxation_training"].append(time.time())

# Train the network in an incremental manner and predict the results in each load step
for i in range(steps):
    current_pressure = max_pressure / steps * (i + 1)
    print(f"\nTraining for a pressure of {current_pressure}.\n")
    time_dict["simulation_compiling_adam"].append(time.time())
    model.compile(
        "adam",
        lr=learning_rate_adam,  # decay=("exponential", exponential_decay)
    )
    time_dict["simulation_compiling_adam"].append(time.time())
    time_dict["simulation_training_adam"].append(time.time())
    losshistory, train_state = model.train(
        iterations=adam_iterations,
        display_every=100,
        callbacks=[early for _ in [1] if earlystopping],
    )
    time_dict["simulation_training_adam"].append(time.time())

    if lbfgs_iterations > 0:
        time_dict["simulation_compiling_lbfgs"].append(time.time())
        dde.optimizers.config.set_LBFGS_options(maxiter=lbfgs_iterations)
        model.compile("L-BFGS")
        time_dict["simulation_compiling_lbfgs"].append(time.time())
        time_dict["simulation_training_lbfgs"].append(time.time())
        losshistory, train_state = model.train(display_every=1000)
        time_dict["simulation_training_lbfgs"].append(time.time())

    # Save the EPINN results
    time_dict["simulation_prediction"].append(time.time())
    points, _, cell_types, elements = geom.get_mesh()
    n_nodes_per_cell = elements.shape[1]
    n_cells = elements.shape[0]
    n_points = points.shape[0]
    cells = np.hstack([np.insert(elem, 0, n_nodes_per_cell) for elem in elements])
    cells = np.array(cells, dtype=np.int64)
    cell_types = np.array(cell_types, dtype=np.uint8)
    grid = pv.UnstructuredGrid(
        cells, cell_types, np.c_[points, np.zeros((n_points, 1))]
    )
    output = model.predict(points)
    displacement_pred = np.column_stack((output[:, 0:1], output[:, 1:2]))
    sigma_xx, sigma_yy, sigma_xy, _ = model.predict(points, operator=cauchy_stress_2D)
    cauchy_stress_pred = np.column_stack((sigma_xx, sigma_yy, sigma_xy))
    grid.point_data["pred_displacement"] = np.c_[
        displacement_pred, np.zeros((n_points, 1))
    ]
    grid.point_data["pred_cauchy_stress"] = np.column_stack(
        (
            cauchy_stress_pred[:, 0],
            cauchy_stress_pred[:, 1],
            np.zeros((n_points, 1)),
            cauchy_stress_pred[:, 2],
            np.zeros((n_points, 1)),
            np.zeros((n_points, 1)),
        )
    )

    sigma_rr, sigma_thetatheta, sigma_rtheta = polar_transformation_2d(
        sigma_xx, sigma_yy, sigma_xy, points
    )
    cauchy_stress_polar_pred = np.column_stack(
        (sigma_rr, sigma_thetatheta, sigma_rtheta)
    )
    grid.point_data["pred_cauchy_stress_polar"] = np.column_stack(
        (
            cauchy_stress_polar_pred[:, 0],
            cauchy_stress_polar_pred[:, 1],
            np.zeros((n_points, 1)),
            cauchy_stress_polar_pred[:, 2],
            np.zeros((n_points, 1)),
            np.zeros((n_points, 1)),
        )
    )

    # Compare the results with the FEM reference at the available integer loads
    reference_index = int(round(current_pressure))
    if np.isclose(current_pressure, reference_index) and 1 <= reference_index <= 10:
        fem_path = (
            Path(__file__).parents[3]
            / "fem_references"
            / "paper-epinn-data-reference"
            / "2d_pressure_lame"
        )
        fem_reference = pv.read(
            fem_path / f"fem_reference_2d_pressure_lame_{reference_index:02}.vtu"
        )
        points_fem = fem_reference.points
        displacement_fem = fem_reference.point_data["displacement"]
        cauchy_stress_fem = fem_reference.point_data["nodal_cauchy_stresses_xyz"]

        # Compute predictions on FEM nodes
        displacement_pred_on_fem_mesh = model.predict(points_fem[:, 0:2])
        (
            sigma_xx_pred_on_fem_mesh,
            sigma_yy_pred_on_fem_mesh,
            sigma_xy_pred_on_fem_mesh,
            _,
        ) = model.predict(points_fem[:, 0:2], operator=cauchy_stress_2D)
        cauchy_stress_pred_on_fem_mesh = np.column_stack(
            (
                sigma_xx_pred_on_fem_mesh,
                sigma_yy_pred_on_fem_mesh,
                np.zeros_like(sigma_xx_pred_on_fem_mesh),
                sigma_xy_pred_on_fem_mesh,
                np.zeros_like(sigma_xx_pred_on_fem_mesh),
                np.zeros_like(sigma_xx_pred_on_fem_mesh),
            )
        )
        (
            sigma_rr_pred_on_fem_mesh,
            sigma_thetatheta_pred_on_fem_mesh,
            sigma_rtheta_pred_on_fem_mesh,
        ) = polar_transformation_2d(
            sigma_xx_pred_on_fem_mesh,
            sigma_yy_pred_on_fem_mesh,
            sigma_xy_pred_on_fem_mesh,
            points_fem,
        )
        cauchy_stress_polar_pred_on_fem_mesh = np.column_stack(
            (
                sigma_rr_pred_on_fem_mesh,
                sigma_thetatheta_pred_on_fem_mesh,
                np.zeros_like(sigma_rr_pred_on_fem_mesh),
                sigma_rtheta_pred_on_fem_mesh,
                np.zeros_like(sigma_rr_pred_on_fem_mesh),
                np.zeros_like(sigma_rr_pred_on_fem_mesh),
            )
        )
        (
            sigma_rr_fem,
            sigma_thetatheta_fem,
            sigma_rtheta_fem,
        ) = polar_transformation_2d(
            cauchy_stress_fem[:, 0:1],
            cauchy_stress_fem[:, 1:2],
            cauchy_stress_fem[:, 3:4],
            points_fem,
        )
        cauchy_stress_polar_fem = np.column_stack(
            (
                sigma_rr_fem,
                sigma_thetatheta_fem,
                cauchy_stress_fem[:, 2],
                sigma_rtheta_fem,
                cauchy_stress_fem[:, 4],
                cauchy_stress_fem[:, 5],
            )
        )
        tensor_cauchy_stress_pred_on_fem_mesh = np.transpose(
            np.array(
                [
                    [
                        sigma_xx_pred_on_fem_mesh.flatten(),
                        sigma_xy_pred_on_fem_mesh.flatten(),
                    ],
                    [
                        sigma_xy_pred_on_fem_mesh.flatten(),
                        sigma_yy_pred_on_fem_mesh.flatten(),
                    ],
                ]
            ),
            (2, 0, 1),
        )
        tensor_cauchy_stress_fem = np.array(
            [
                [
                    cauchy_stress_fem[:, 0],
                    cauchy_stress_fem[:, 3],
                    cauchy_stress_fem[:, 3],
                    cauchy_stress_fem[:, 1],
                ]
            ]
        ).T.reshape(-1, 2, 2)

        # Compute relative L2-error
        volume_integral = fem_reference.copy()
        volume_integral.point_data["squared_error_disp"] = (
            np.linalg.norm(displacement_pred_on_fem_mesh - displacement_fem, axis=1)
            ** 2
        )
        volume_integral.point_data["squared_disp"] = (
            np.linalg.norm(displacement_fem, axis=1) ** 2
        )
        volume_integral.point_data["squared_error_stress"] = (
            np.linalg.norm(
                tensor_cauchy_stress_pred_on_fem_mesh - tensor_cauchy_stress_fem,
                axis=(1, 2),
                ord="fro",
            )
            ** 2
        )
        volume_integral.point_data["squared_stress"] = (
            np.linalg.norm(tensor_cauchy_stress_fem, axis=(1, 2), ord="fro") ** 2
        )
        volume_integral = volume_integral.integrate_data()
        l2_iteration.append(train_state.step)
        rel_l2_error_disp_nodal_integrated.append(
            np.sqrt(
                volume_integral.point_data["squared_error_disp"][0]
                / volume_integral.point_data["squared_disp"][0]
            )
        )
        print(
            "Relative continuum L2 error "
            f"(nodal displacement interpolation): {rel_l2_error_disp_nodal_integrated[-1]}"
        )
        rel_l2_error_stress_nodal_integrated.append(
            np.sqrt(
                volume_integral.point_data["squared_error_stress"][0]
                / volume_integral.point_data["squared_stress"][0]
            )
        )
        print(
            "Relative continuum L2 error "
            f"(nodal stress interpolation):       {rel_l2_error_stress_nodal_integrated[-1]}"
        )

        # Compute mean absolute error
        print(
            f"Mean absolute error for displacement: {np.linalg.norm(displacement_pred_on_fem_mesh - displacement_fem) / len(displacement_fem)}"
        )
        print(
            f"Mean absolute error for stress:       {np.mean(np.linalg.norm(tensor_cauchy_stress_pred_on_fem_mesh - tensor_cauchy_stress_fem, axis=(1, 2), ord='fro'))}"
        )

        # Create output with relative pointwise errors
        fem_reference.point_data["displacement_prediction"] = np.hstack(
            (
                displacement_pred_on_fem_mesh,
                np.zeros_like(displacement_pred_on_fem_mesh[:, 0:1]),
            )
        )
        fem_reference.point_data["cauchy_stresses_prediction"] = (
            cauchy_stress_pred_on_fem_mesh
        )
        fem_reference.point_data["cauchy_stresses_polar_prediction"] = (
            cauchy_stress_polar_pred_on_fem_mesh
        )
        fem_reference.point_data["cauchy_stresses_polar_fem"] = cauchy_stress_polar_fem
        fem_reference.point_data["absolute_displacement_error"] = np.hstack(
            (
                abs(displacement_pred_on_fem_mesh - displacement_fem),
                np.zeros_like(displacement_pred_on_fem_mesh[:, 0:1]),
            )
        )
        fem_reference.point_data["absolute_cauchy_stress_error"] = abs(
            cauchy_stress_pred_on_fem_mesh - cauchy_stress_fem
        )
        fem_reference.point_data["absolute_cauchy_stress_polar_error"] = np.abs(
            cauchy_stress_polar_pred_on_fem_mesh - cauchy_stress_polar_fem
        )
        fem_reference.point_data["relative_displacement_error"] = np.divide(
            np.abs(displacement_pred_on_fem_mesh - displacement_fem),
            np.abs(displacement_fem),
            out=np.zeros_like(displacement_fem, dtype=float),
            where=displacement_fem != 0,
        )
        fem_reference.point_data["relative_cauchy_stress_error"] = np.divide(
            np.abs(cauchy_stress_pred_on_fem_mesh - cauchy_stress_fem),
            np.abs(cauchy_stress_fem),
            out=np.zeros_like(cauchy_stress_fem, dtype=float),
            where=cauchy_stress_fem != 0,
        )
        fem_reference.point_data["relative_cauchy_stress_polar_error"] = np.divide(
            np.abs(cauchy_stress_polar_pred_on_fem_mesh - cauchy_stress_polar_fem),
            np.abs(cauchy_stress_polar_fem),
            out=np.zeros_like(cauchy_stress_polar_fem, dtype=float),
            where=cauchy_stress_polar_fem != 0,
        )
        file_path_fem_compare = os.path.join(
            model_path,
            f"{simulation_case}_fem_compare_{reference_index:02}",
        )
        fem_reference.save(f"{file_path_fem_compare}.vtu")

    # Save compared results
    file_path = os.path.join(
        model_path, f"{simulation_case}_{int(current_pressure):02}"
    )
    grid.save(f"{file_path}.vtu")
    time_dict["simulation_prediction"].append(time.time())

# Save the trained network parameters
model.save(f"{model_path}/{simulation_case}")
dde.saveplot(
    losshistory,
    train_state,
    issave=True,
    isplot=False,
    output_dir=model_path,
    loss_fname=f"{simulation_case}-{train_state.step}_loss.dat",
    train_fname=f"{simulation_case}-{train_state.step}_train.dat",
    test_fname=f"{simulation_case}-{train_state.step}_test.dat",
)

# Plot the energy over the iterations
fig1, ax1 = plt.subplots(1, 2, figsize=(20, 8))
ax1[0].plot(
    losshistory.steps,
    [loss[0] for loss in losshistory.loss_train],
    label="Internal energy",
    marker="x",
)
ax1[0].plot(
    losshistory.steps,
    [loss[1] for loss in losshistory.loss_train],
    label="External work",
    marker="x",
)
ax1[0].plot(
    losshistory.steps,
    [sum(losses) for losses in losshistory.loss_train],
    label="Total energy",
    marker="x",
)
ax1[0].set_xlabel("Iterations", size=17)
ax1[0].set_ylabel("Energy", size=17)
ax1[0].tick_params(axis="both", labelsize=15)
ax1[0].legend(fontsize=17)
ax1[0].grid()

ax1[1].plot(
    losshistory.steps,
    [abs(loss[0]) for loss in losshistory.loss_train],
    label="Internal energy",
    marker="x",
)
ax1[1].plot(
    losshistory.steps,
    [abs(loss[1]) for loss in losshistory.loss_train],
    label="External work",
    marker="x",
)
ax1[1].plot(
    losshistory.steps,
    [abs(sum(losses)) for losses in losshistory.loss_train],
    label="Total energy",
    marker="x",
)
ax1[1].set_xlabel("Iterations", size=17)
ax1[1].set_ylabel("Energy", size=17)
ax1[1].set_yscale("log")
ax1[1].tick_params(axis="both", labelsize=15)
ax1[1].legend(fontsize=17)
ax1[1].grid()
plt.tight_layout()
fig1.savefig(
    f"{model_path}/{simulation_case}-{train_state.step}_loss_plot.png", dpi=300
)


time_dict["total"].append(time.time())

# Print times to output file
with open(
    f"{model_path}/{simulation_case}-{train_state.step}_times.txt", "w"
) as text_file:
    print(f"Compilation and training times in       [s]", file=text_file)
    print(f"==============================================", file=text_file)
    print(
        f"Meshing:                              {(time_dict['meshing'][1] - time_dict['meshing'][0]):8.3f}",
        file=text_file,
    )
    print(
        f"Building element information:         {(time_dict['element_information'][1] - time_dict['element_information'][0]):8.3f}",
        file=text_file,
    )
    if relaxation:
        print(
            f"Relaxation compilation (adam):        {(time_dict['relaxation_compiling'][1] - time_dict['relaxation_compiling'][0]):8.3f}",
            file=text_file,
        )
        print(
            f"Relaxation training (adam):           {(time_dict['relaxation_training'][1] - time_dict['relaxation_training'][0]):8.3f}",
            file=text_file,
        )
        print(
            f"Relaxation compilation (L-BFGS):      {(time_dict['relaxation_compiling'][3] - time_dict['relaxation_compiling'][2]):8.3f}",
            file=text_file,
        )
        print(
            f"Relaxation training (L-BFGS):         {(time_dict['relaxation_training'][3] - time_dict['relaxation_training'][2]):8.3f}",
            file=text_file,
        )
    if steps > 1:
        for i in range(steps):
            print(f"----------------------------------------------", file=text_file)
            print(
                f"   Load step {(i + 1):2d} compilation (adam):   {(time_dict['simulation_compiling_adam'][(2 * i) + 1] - time_dict['simulation_compiling_adam'][2 * i]):8.3f}",
                file=text_file,
            )
            print(
                f"   Load step {(i + 1):2d} training (adam):      {(time_dict['simulation_training_adam'][(2 * i) + 1] - time_dict['simulation_training_adam'][2 * i]):8.3f}",
                file=text_file,
            )
            if lbfgs_iterations > 0:
                print(
                    f"   Load step {(i + 1):2d} compilation (L-BFGS): {(time_dict['simulation_compiling_lbfgs'][(2 * i) + 1] - time_dict['simulation_compiling_lbfgs'][2 * i]):8.3f}",
                    file=text_file,
                )
                print(
                    f"   Load step {(i + 1):2d} training (L-BFGS):    {(time_dict['simulation_training_lbfgs'][(2 * i) + 1] - time_dict['simulation_training_lbfgs'][2 * i]):8.3f}",
                    file=text_file,
                )
            print(
                f"   Load step {(i + 1):2d} prediction:           {(time_dict['simulation_prediction'][(2 * i) + 1] - time_dict['simulation_prediction'][2 * i]):8.3f}",
                file=text_file,
            )
        print(f"==============================================", file=text_file)
    print(
        f"Total compilation (adam):         {(sum(time_dict['simulation_compiling_adam'][1::2]) - (sum(time_dict['simulation_compiling_adam'][::2]))):12.3f}",
        file=text_file,
    )
    print(
        f"Total training (adam):            {(sum(time_dict['simulation_training_adam'][1::2]) - (sum(time_dict['simulation_training_adam'][::2]))):12.3f}",
        file=text_file,
    )
    if lbfgs_iterations > 0:
        print(
            f"Total compilation (L-BFGS):       {(sum(time_dict['simulation_compiling_lbfgs'][1::2]) - (sum(time_dict['simulation_compiling_lbfgs'][::2]))):12.3f}",
            file=text_file,
        )
        print(
            f"Total training (L-BFGS):          {(sum(time_dict['simulation_training_lbfgs'][1::2]) - (sum(time_dict['simulation_training_lbfgs'][::2]))):12.3f}",
            file=text_file,
        )
    print(
        f"Total prediction:                 {(sum(time_dict['simulation_prediction'][1::2]) - (sum(time_dict['simulation_prediction'][::2]))):12.3f}",
        file=text_file,
    )
    print(f"==============================================", file=text_file)
    print(
        f"Total:                            {(time_dict['total'][1] - time_dict['total'][0]):12.3f}",
        file=text_file,
    )
