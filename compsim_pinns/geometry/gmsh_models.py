"""Module with geometry class definitions."""

import sys
from collections.abc import Mapping

import gmsh
import numpy as np


class Line_1D(object):
    def __init__(self, coord_left, coord_right, mesh_size=0.1, gmsh_options=None):
        """
        Initializes a 1D line-segment geometry definition.

        Parameters
        ----------
        coord_left : float
            Left endpoint coordinate of the line segment.
        coord_right : float
            Right endpoint coordinate of the line segment.
        mesh_size : float, optional
            Relative mesh-size factor used during mesh generation.
        gmsh_options : dict, optional
            Additional Gmsh options applied before mesh generation.
        """
        self.coord_left = coord_left
        self.coord_right = coord_right
        self.mesh_size = mesh_size
        self.gmsh_options = gmsh_options

    def generateGmshModel(self, visualize_mesh=False):
        """
        Generates a 1D line segment.

        Parameters
        ----------
        visualize_mesh : boolean
            A boolean value whether to open the mesh in the Gmsh GUI after generation (defaults to false).

        Returns
        -------
        gmsh_model: Object
            Gmsh model
        """

        # Parameters
        x0 = self.coord_left
        y0 = 0
        z0 = 0
        x1 = self.coord_right
        y1 = 0
        z1 = 0

        if x1 <= x0:
            raise ValueError(
                f"coord_right must be greater than coord_left, got {x1} <= {x0}."
            )

        l = x1 - x0
        # Mesh size.
        lcar = self.mesh_size * l

        # create gmsh model instance
        gmsh_model = gmsh.model

        # initialize gmsh
        gmsh.initialize(sys.argv)

        gmsh.option.setNumber("Mesh.CharacteristicLengthMin", lcar)
        gmsh.option.setNumber("Mesh.CharacteristicLengthMax", lcar)

        if self.gmsh_options:
            for command, value in self.gmsh_options.items():
                if type(value).__name__ == "str":
                    gmsh.option.setString(command, value)
                else:
                    gmsh.option.setNumber(command, value)

        point_a = gmsh.model.geo.addPoint(x0, y0, z0)
        point_b = gmsh.model.geo.addPoint(x1, y1, z1)

        gmsh_model.geo.addLine(point_a, point_b)

        gmsh_model.geo.synchronize()

        # generate mesh
        gmsh_model.mesh.generate(1)

        if visualize_mesh:
            if "-nopopup" not in sys.argv:
                gmsh.fltk.run()

        return gmsh_model


class Block_2D(object):
    def __init__(
        self, coord_left_corner, coord_right_corner, mesh_size=0.15, gmsh_options=None
    ):
        """
        Initializes a 2D rectangular block geometry definition.

        Parameters
        ----------
        coord_left_corner : list or tuple of float
            Coordinates of the lower-left corner as [x0, y0].
        coord_right_corner : list or tuple of float
            Coordinates of the upper-right corner as [x1, y1].
        mesh_size : float, optional
            Relative mesh-size factor used during mesh generation.
        gmsh_options : dict, optional
            Additional Gmsh options applied before mesh generation.
        """
        self.coord_left_corner = coord_left_corner
        self.coord_right_corner = coord_right_corner
        self.mesh_size = mesh_size
        self.gmsh_options = gmsh_options

    def generateGmshModel(self, visualize_mesh=False):
        """
        Generates a 2D rectangular block.

        Parameters
        ----------
        visualize_mesh : boolean
            A boolean value whether to open the mesh in the Gmsh GUI after generation (defaults to false).

        Returns
        -------
        gmsh_model: Object
            Gmsh model
        """

        # Parameters
        x0 = self.coord_left_corner[0]
        y0 = self.coord_left_corner[1]
        x1 = self.coord_right_corner[0]
        y1 = self.coord_right_corner[1]
        if x1 <= x0:
            raise ValueError(
                "coord_right_corner[0] must be greater than "
                f"coord_left_corner[0], got {x1} <= {x0}."
            )
        if y1 <= y0:
            raise ValueError(
                "coord_right_corner[1] must be greater than "
                f"coord_left_corner[1], got {y1} <= {y0}."
            )
        l = x1 - x0
        h = y1 - y0
        # Mesh size.
        lcar = self.mesh_size * min(h, l)

        # create gmsh model instance
        gmsh_model = gmsh.model
        factory = gmsh_model.occ

        # initialize gmsh
        gmsh.initialize(sys.argv)

        gmsh.option.setNumber("Mesh.CharacteristicLengthMin", lcar)
        gmsh.option.setNumber("Mesh.CharacteristicLengthMax", lcar)

        if self.gmsh_options:
            for command, value in self.gmsh_options.items():
                if type(value).__name__ == "str":
                    gmsh.option.setString(command, value)
                else:
                    gmsh.option.setNumber(command, value)

        gmsh_model.add("Rectangle")

        factory.addRectangle(x0, y0, 0, l, h)

        gmsh_model.occ.synchronize()

        # generate mesh
        gmsh_model.mesh.generate(2)

        if visualize_mesh:
            if "-nopopup" not in sys.argv:
                gmsh.fltk.run()

        return gmsh_model


class Block_2D_structured(object):
    """Generate a rectangular two-dimensional structured quadrilateral mesh."""

    def __init__(
        self, coord_left_corner, coord_right_corner, mesh_size=0.26, gmsh_options=None
    ):
        """Initialize the block bounds, relative mesh size, and Gmsh options."""
        self.coord_left_corner = coord_left_corner
        self.coord_right_corner = coord_right_corner
        self.mesh_size = mesh_size
        self.gmsh_options = gmsh_options

    def generateGmshModel(self, visualize_mesh=False):
        """
        Generates structured 2D mesh.

        Parameters
        ----------
        visualize_mesh : boolean
            a boolean value to show the mesh using Gmsh or not
        Returns
        -------
        gmsh_model: Object
            gmsh model
        """

        # Parameters
        x0 = self.coord_left_corner[0]
        y0 = self.coord_left_corner[1]
        x1 = self.coord_right_corner[0]
        y1 = self.coord_right_corner[1]
        if x1 <= x0 or y1 <= y0:
            raise ValueError(
                "The right corner must be greater than the left corner in both "
                "coordinate directions."
            )
        l = x1 - x0
        h = y1 - y0
        # Mesh size.
        lcar = self.mesh_size * min(h, l)

        # create gmsh model instance
        gmsh_model = gmsh.model

        # initialize gmsh
        gmsh.initialize(sys.argv)

        gmsh.option.setNumber("Mesh.CharacteristicLengthMin", lcar)
        gmsh.option.setNumber("Mesh.CharacteristicLengthMax", lcar)

        if self.gmsh_options:
            for command, value in self.gmsh_options.items():
                if type(value).__name__ == "str":
                    gmsh.option.setString(command, value)
                else:
                    gmsh.option.setNumber(command, value)

        gmsh_model.add("Rectangle")

        rectangle = gmsh_model.occ.addRectangle(x0, y0, 0, l, h)

        gmsh_model.occ.synchronize()

        boundary_curves = gmsh_model.getBoundary([(2, rectangle)], oriented=False)

        for _, curve_tag in boundary_curves:
            xmin, ymin, _, xmax, ymax, _ = gmsh_model.getBoundingBox(1, curve_tag)
            curve_length = max(abs(xmax - xmin), abs(ymax - ymin))
            n_points = max(2, int(np.ceil(curve_length / lcar)) + 1)
            gmsh_model.mesh.setTransfiniteCurve(curve_tag, n_points)

        gmsh_model.mesh.setTransfiniteSurface(rectangle)
        gmsh_model.mesh.setRecombine(2, rectangle)

        # generate mesh
        gmsh_model.mesh.generate(2)

        if visualize_mesh:
            if "-nopopup" not in sys.argv:
                gmsh.fltk.run()

        return gmsh_model


class Block_2D_square(object):
    def __init__(
        self, coord_left_corner, coord_right_corner, mesh_size=0.25, gmsh_options=None
    ):
        """
        Initializes a 2D rectangular block with a structured square mesh.

        Parameters
        ----------
        coord_left_corner : list or tuple of float
            Coordinates of the lower-left corner as [x0, y0].
        coord_right_corner : list or tuple of float
            Coordinates of the upper-right corner as [x1, y1].
        mesh_size : float, optional
            Side length of each square mesh element.
        gmsh_options : dict, optional
            Additional Gmsh options applied before mesh generation.
        """
        self.coord_left_corner = coord_left_corner
        self.coord_right_corner = coord_right_corner
        self.mesh_size = mesh_size
        self.gmsh_options = gmsh_options

    def generateGmshModel(self, visualize_mesh=False):
        """
        Generates a 2D rectangular block with a structured square mesh.

        Parameters
        ----------
        visualize_mesh : boolean
            A boolean value whether to open the mesh in the Gmsh GUI after generation (defaults to false).

        Returns
        -------
        gmsh_model: Object
            Gmsh model
        """

        # Parameters
        x0 = self.coord_left_corner[0]
        y0 = self.coord_left_corner[1]
        x1 = self.coord_right_corner[0]
        y1 = self.coord_right_corner[1]
        if x1 <= x0:
            raise ValueError(
                "coord_right_corner[0] must be greater than "
                f"coord_left_corner[0], got {x1} <= {x0}."
            )
        if y1 <= y0:
            raise ValueError(
                "coord_right_corner[1] must be greater than "
                f"coord_left_corner[1], got {y1} <= {y0}."
            )
        l_x = x1 - x0
        l_y = y1 - y0
        # Number of subdivisions
        n_x, n_y = l_x / self.mesh_size, l_y / self.mesh_size
        if (abs(n_x - round(n_x)) > 1e-9) or (abs(n_y - round(n_y)) > 1e-9):
            raise ValueError(f"Mesh size leads to impossible mesh division.")
        n_x, n_y = int(n_x), int(n_y)

        # Build rectangle with the built-in geometry kernel to control edges explicitly
        gmsh.initialize(sys.argv)
        gmsh_model = gmsh.model
        geo = gmsh_model.geo
        # Points
        p1 = geo.addPoint(x0, y0, 0)
        p2 = geo.addPoint(x1, y0, 0)
        p3 = geo.addPoint(x1, y1, 0)
        p4 = geo.addPoint(x0, y1, 0)
        # Lines
        l1 = geo.addLine(p1, p2)
        l2 = geo.addLine(p2, p3)
        l3 = geo.addLine(p3, p4)
        l4 = geo.addLine(p4, p1)
        # Curves
        cl = geo.addCurveLoop([l1, l2, l3, l4])
        s = geo.addPlaneSurface([cl])
        # Synchronize before setting transfinite constraints
        geo.synchronize()
        # Transfinite lines: number of *nodes* along the curve. Use nx+1, ny+1.
        gmsh_model.mesh.setTransfiniteCurve(l1, n_x + 1)
        gmsh_model.mesh.setTransfiniteCurve(l3, n_x + 1)
        gmsh_model.mesh.setTransfiniteCurve(l2, n_y + 1)
        gmsh_model.mesh.setTransfiniteCurve(l4, n_y + 1)
        # Structured surface + recombine to quads
        gmsh_model.mesh.setTransfiniteSurface(s)
        gmsh_model.mesh.setRecombine(2, s)
        # Generate mesh
        gmsh_model.mesh.generate()

        # Visualize mesh
        if visualize_mesh:
            if "-nopopup" not in sys.argv:
                gmsh.fltk.run()

        return gmsh_model


class Rectangle_4PointBending(object):
    def __init__(
        self,
        l_beam,
        h_beam,
        region_size_dict,
        mesh_size=0.15,
        refine_factor=12,
        gmsh_options=None,
    ):
        """
        Initializes a four-point bending beam geometry definition.

        Parameters
        ----------
        l_beam : float
            Length of the rectangular beam.
        h_beam : float
            Height of the rectangular beam.
        region_size_dict : dict
            Partition-region definitions with start positions and increments.
        mesh_size : float, optional
            Target mesh size used during mesh generation.
        refine_factor : float, optional
            Factor used to reduce the mesh size near partitioned regions.
        gmsh_options : dict, optional
            Additional Gmsh options applied before mesh generation.
        """
        self.l_beam = l_beam
        self.h_beam = h_beam
        self.region_size_dict = region_size_dict
        self.mesh_size = mesh_size
        self.gmsh_options = gmsh_options
        self.refine_factor = refine_factor

    def generateGmshModel(self, visualize_mesh=False):
        """
        Generates a rectangular beam with partitioned mesh for four-point bending.

        Parameters
        ----------
        visualize_mesh : boolean
            A boolean value whether to open the mesh in the Gmsh GUI after generation (defaults to false).

        Returns
        -------
        gmsh_model: Object
            Gmsh model
        """

        # Mesh size.
        lc = self.mesh_size  # * min(self.l_beam,self.h_beam)

        # create gmsh model instance
        gmsh_model = gmsh.model

        # initialize gmsh
        gmsh.initialize(sys.argv)

        if self.gmsh_options:
            for command, value in self.gmsh_options.items():
                if type(value).__name__ == "str":
                    gmsh.option.setString(command, value)
                else:
                    gmsh.option.setNumber(command, value)

        gmsh_model.add("Beam with partitioned mesh")

        #  corner points
        c1 = gmsh_model.geo.addPoint(0, 0, 0, lc)  # left bottom, origin
        c2 = gmsh_model.geo.addPoint(self.l_beam, 0, 0, lc)  # right bottom
        c3 = gmsh_model.geo.addPoint(self.l_beam, self.h_beam, 0, lc)  # right top
        c4 = gmsh_model.geo.addPoint(0, self.h_beam, 0, lc)  # left top

        # location points
        p1 = gmsh_model.geo.addPoint(
            self.region_size_dict["r1"]["start"], 0, 0, lc
        )  # p1
        p2 = gmsh_model.geo.addPoint(
            self.region_size_dict["r1"]["start"]
            + self.region_size_dict["r1"]["increment"],
            0,
            0,
            lc,
        )  # p2
        p3 = gmsh_model.geo.addPoint(
            self.region_size_dict["r2"]["start"], 0, 0, lc
        )  # p3
        p4 = gmsh_model.geo.addPoint(
            self.region_size_dict["r2"]["start"]
            + self.region_size_dict["r2"]["increment"],
            0,
            0,
            lc,
        )  # p4
        p5 = gmsh_model.geo.addPoint(
            self.region_size_dict["r3"]["start"], self.h_beam, 0, lc
        )  # p5
        p6 = gmsh_model.geo.addPoint(
            self.region_size_dict["r3"]["start"]
            + self.region_size_dict["r3"]["increment"],
            self.h_beam,
            0,
            lc,
        )  # p6
        p7 = gmsh_model.geo.addPoint(
            self.region_size_dict["r4"]["start"], self.h_beam, 0, lc
        )  # p7
        p8 = gmsh_model.geo.addPoint(
            self.region_size_dict["r4"]["start"]
            + self.region_size_dict["r4"]["increment"],
            self.h_beam,
            0,
            lc,
        )  # p8

        # generate lines (use counter-clockwise direction)
        gmsh_model.geo.addLine(c1, p1)
        gmsh_model.geo.addLine(p1, p2)
        gmsh_model.geo.addLine(p2, p3)
        gmsh_model.geo.addLine(p3, p4)
        gmsh_model.geo.addLine(p4, c2)
        gmsh_model.geo.addLine(c2, c3)
        gmsh_model.geo.addLine(c3, p8)
        gmsh_model.geo.addLine(p8, p7)
        gmsh_model.geo.addLine(p7, p6)
        gmsh_model.geo.addLine(p6, p5)
        gmsh_model.geo.addLine(p5, c4)
        gmsh_model.geo.addLine(c4, c1)

        # The third elementary entity is the surface. In order to define a simple
        # rectangular surface from the four curves defined above, a curve loop has first
        # to be defined.
        curve_loop = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12]
        gmsh_model.geo.addCurveLoop(curve_loop, 1)

        # We can then define the surface as a list of curve loops (only one here,
        # representing the external contour, since there are no holes--see `t4.py' for
        # an example of a surface with a hole):
        gmsh_model.geo.addPlaneSurface([1], 1)

        # Before they can be meshed (and, more generally, before they can be used by API
        # functions outside of the built-in CAD kernel functions), the CAD entities must
        # be synchronized with the Gmsh model
        gmsh_model.geo.synchronize()

        if self.refine_factor:
            gmsh_model.mesh.field.add("Distance", 1)
            gmsh_model.mesh.field.setNumbers(1, "CurvesList", [2, 4, 8, 10])
            gmsh_model.mesh.field.setNumber(1, "Sampling", 100)

            gmsh_model.mesh.field.add("Threshold", 2)
            gmsh_model.mesh.field.setNumber(2, "InField", 1)
            gmsh_model.mesh.field.setNumber(2, "SizeMin", lc / self.refine_factor)
            gmsh_model.mesh.field.setNumber(2, "SizeMax", lc)
            gmsh_model.mesh.field.setNumber(2, "DistMin", 0.01)
            gmsh_model.mesh.field.setNumber(2, "DistMax", 0.02)

            gmsh_model.mesh.field.add("Min", 3)
            gmsh_model.mesh.field.setNumbers(3, "FieldsList", [2, 3])

            gmsh_model.mesh.field.setAsBackgroundMesh(3)

        # generate mesh
        gmsh_model.mesh.generate(2)

        if visualize_mesh:
            if "-nopopup" not in sys.argv:
                gmsh.fltk.run()

        return gmsh_model


class Rectangle_4PointBendingCentered(object):
    def __init__(
        self,
        coord_left_corner,
        coord_right_corner,
        region_size_dict,
        mesh_size=0.15,
        refine_factor=12,
        gmsh_options=None,
    ):
        """
        Initializes a centered four-point bending beam geometry definition.

        Parameters
        ----------
        coord_left_corner : list or tuple of float
            Coordinates of the lower-left corner as [x0, y0].
        coord_right_corner : list or tuple of float
            Coordinates of the upper-right corner as [x1, y1].
        region_size_dict : dict
            Centered partition-region definitions with centers and deviations.
        mesh_size : float, optional
            Target mesh size used during mesh generation.
        refine_factor : float, optional
            Factor used to reduce the mesh size near partitioned regions.
        gmsh_options : dict, optional
            Additional Gmsh options applied before mesh generation.
        """
        self.coord_left_corner = coord_left_corner
        self.coord_right_corner = coord_right_corner
        self.region_size_dict = region_size_dict
        self.mesh_size = mesh_size
        self.gmsh_options = gmsh_options
        self.refine_factor = refine_factor

    def generateGmshModel(self, visualize_mesh=False):
        """
        Generates a rectangular beam with centered partitioned regions for four-point bending.

        Parameters
        ----------
        visualize_mesh : boolean
            A boolean value whether to open the mesh in the Gmsh GUI after generation (defaults to false).

        Returns
        -------
        gmsh_model: Object
            Gmsh model
        """

        # Mesh size.
        lc = self.mesh_size  # * min(self.l_beam,self.h_beam)

        # create gmsh model instance
        gmsh_model = gmsh.model

        # initialize gmsh
        gmsh.initialize(sys.argv)

        if self.gmsh_options:
            for command, value in self.gmsh_options.items():
                if type(value).__name__ == "str":
                    gmsh.option.setString(command, value)
                else:
                    gmsh.option.setNumber(command, value)

        gmsh_model.add("Beam with partitioned mesh")

        x0 = self.coord_left_corner[0]
        y0 = self.coord_left_corner[1]
        x1 = self.coord_right_corner[0]
        y1 = self.coord_right_corner[1]

        #  corner points
        c1 = gmsh_model.geo.addPoint(x0, y0, 0, lc)  # left bottom, origin
        c2 = gmsh_model.geo.addPoint(x1, y0, 0, lc)  # right bottom
        c3 = gmsh_model.geo.addPoint(x1, y1, 0, lc)  # right top
        c4 = gmsh_model.geo.addPoint(x0, y1, 0, lc)  # left top

        # location points
        p1 = gmsh_model.geo.addPoint(
            self.region_size_dict["r1"]["center"]
            - self.region_size_dict["r1"]["deviation"],
            y0,
            0,
            lc,
        )  # p1
        p2 = gmsh_model.geo.addPoint(
            self.region_size_dict["r1"]["center"]
            + self.region_size_dict["r1"]["deviation"],
            y0,
            0,
            lc,
        )  # p2
        p3 = gmsh_model.geo.addPoint(
            self.region_size_dict["r2"]["center"]
            - self.region_size_dict["r2"]["deviation"],
            y0,
            0,
            lc,
        )  # p3
        p4 = gmsh_model.geo.addPoint(
            self.region_size_dict["r2"]["center"]
            + self.region_size_dict["r2"]["deviation"],
            y0,
            0,
            lc,
        )  # p4
        p5 = gmsh_model.geo.addPoint(
            self.region_size_dict["r3"]["center"]
            - self.region_size_dict["r3"]["deviation"],
            y1,
            0,
            lc,
        )  # p5
        p6 = gmsh_model.geo.addPoint(
            self.region_size_dict["r3"]["center"]
            + self.region_size_dict["r3"]["deviation"],
            y1,
            0,
            lc,
        )  # p6
        p7 = gmsh_model.geo.addPoint(
            self.region_size_dict["r4"]["center"]
            - self.region_size_dict["r4"]["deviation"],
            y1,
            0,
            lc,
        )  # p7
        p8 = gmsh_model.geo.addPoint(
            self.region_size_dict["r4"]["center"]
            + self.region_size_dict["r4"]["deviation"],
            y1,
            0,
            lc,
        )  # p8

        # generate lines (use counter-clockwise direction)
        gmsh_model.geo.addLine(c1, p1)
        gmsh_model.geo.addLine(p1, p2)
        gmsh_model.geo.addLine(p2, p3)
        gmsh_model.geo.addLine(p3, p4)
        gmsh_model.geo.addLine(p4, c2)
        gmsh_model.geo.addLine(c2, c3)
        gmsh_model.geo.addLine(c3, p8)
        gmsh_model.geo.addLine(p8, p7)
        gmsh_model.geo.addLine(p7, p6)
        gmsh_model.geo.addLine(p6, p5)
        gmsh_model.geo.addLine(p5, c4)
        gmsh_model.geo.addLine(c4, c1)

        # The third elementary entity is the surface. In order to define a simple
        # rectangular surface from the four curves defined above, a curve loop has first
        # to be defined.
        curve_loop = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12]
        gmsh_model.geo.addCurveLoop(curve_loop, 1)

        # We can then define the surface as a list of curve loops (only one here,
        # representing the external contour, since there are no holes--see `t4.py' for
        # an example of a surface with a hole):
        gmsh_model.geo.addPlaneSurface([1], 1)

        # Before they can be meshed (and, more generally, before they can be used by API
        # functions outside of the built-in CAD kernel functions), the CAD entities must
        # be synchronized with the Gmsh model
        gmsh_model.geo.synchronize()

        if self.refine_factor:
            gmsh_model.mesh.field.add("Distance", 1)
            gmsh_model.mesh.field.setNumbers(1, "CurvesList", [2, 4, 8, 10])
            gmsh_model.mesh.field.setNumber(1, "Sampling", 100)

            gmsh_model.mesh.field.add("Threshold", 2)
            gmsh_model.mesh.field.setNumber(2, "InField", 1)
            gmsh_model.mesh.field.setNumber(2, "SizeMin", lc / self.refine_factor)
            gmsh_model.mesh.field.setNumber(2, "SizeMax", lc)
            gmsh_model.mesh.field.setNumber(2, "DistMin", 0.01)
            gmsh_model.mesh.field.setNumber(2, "DistMax", 0.02)

            gmsh_model.mesh.field.add("Min", 3)
            gmsh_model.mesh.field.setNumbers(3, "FieldsList", [2, 3])

            gmsh_model.mesh.field.setAsBackgroundMesh(3)

        # generate mesh
        gmsh_model.mesh.generate(2)

        if visualize_mesh:
            if "-nopopup" not in sys.argv:
                gmsh.fltk.run()

        return gmsh_model


class CooksCantilever2D(object):
    def __init__(
        self,
        origin=[0.0, 0.0],
        length=0.048,
        web_height=0.044,
        load_height=0.016,
        divisions=[48, 16],
        mesh_size=None,
        gmsh_options=None,
    ):
        """
        Initializes Cook's cantilever geometry definition in 2D.

        The geometry follows https://doi.org/10.1007/s11831-020-09477-3.
        Dimensions are in SI units.

        Parameters
        ----------
        origin : list or tuple of float, optional
            Coordinates of the beam origin as [x0, y0].
        length : float, optional
            Beam length in the x-direction.
        web_height : float, optional
            Height of the left-side web.
        load_height : float, optional
            Height of the loaded end face.
        divisions : list or tuple of int, optional
            Structured mesh divisions along [x, y].
        mesh_size : float, optional
            Target mesh size. If omitted, it is derived from dimensions and divisions.
        gmsh_options : dict, optional
            Additional Gmsh options applied before mesh generation.
        """
        self.origin = origin
        self.length = length
        self.web_height = web_height
        self.load_height = load_height
        self.divisions = divisions
        self.mesh_size = mesh_size
        self.gmsh_options = gmsh_options

    def generateGmshModel(self, visualize_mesh=False):
        """
        Generates Cook's cantilever in 2D with a structured quadrilateral mesh.

        The geometry follows https://doi.org/10.1007/s11831-020-09477-3.
        Dimensions are in SI units.

        Parameters
        ----------
        visualize_mesh : boolean
            A boolean value whether to open the mesh in the Gmsh GUI after generation (defaults to false).

        Returns
        -------
        gmsh_model: Object
            Gmsh model
        """
        nx, ny = self.divisions
        x0, y0 = self.origin
        z0 = 0.0
        x1 = x0 + self.length
        y_web = y0 + self.web_height
        y_tip = y_web + self.load_height

        lcar = self.mesh_size
        if lcar is None:
            lcar = min(self.length / nx, self.web_height / ny)

        gmsh.initialize(sys.argv)
        gmsh_model = gmsh.model
        factory = gmsh_model.occ
        mesh = gmsh_model.mesh
        gmsh_model.add("CooksCantilever2D")

        gmsh.option.setNumber("Mesh.CharacteristicLengthMin", lcar)
        gmsh.option.setNumber("Mesh.CharacteristicLengthMax", lcar)
        gmsh.option.setNumber("Mesh.RecombineAll", 1)

        if self.gmsh_options:
            for command, value in self.gmsh_options.items():
                if isinstance(value, str):
                    gmsh.option.setString(command, value)
                else:
                    gmsh.option.setNumber(command, value)

        p1 = factory.addPoint(x0, y0, z0, lcar)
        p2 = factory.addPoint(x1, y_web, z0, lcar)
        p3 = factory.addPoint(x1, y_tip, z0, lcar)
        p4 = factory.addPoint(x0, y_web, z0, lcar)

        l1 = factory.addLine(p1, p2)
        l2 = factory.addLine(p2, p3)
        l3 = factory.addLine(p3, p4)
        l4 = factory.addLine(p4, p1)

        curve_loop = factory.addCurveLoop([l1, l2, l3, l4])
        surface = factory.addPlaneSurface([curve_loop])
        factory.synchronize()

        mesh.setTransfiniteCurve(l1, nx + 1)
        mesh.setTransfiniteCurve(l3, nx + 1)
        mesh.setTransfiniteCurve(l2, ny + 1)
        mesh.setTransfiniteCurve(l4, ny + 1)
        mesh.setTransfiniteSurface(surface, cornerTags=[p1, p2, p3, p4])
        mesh.setRecombine(2, surface)

        mesh.generate(2)

        if visualize_mesh:
            if "-nopopup" not in sys.argv:
                gmsh.fltk.run()

        return gmsh_model


class QuarterDisc(object):
    def __init__(
        self,
        radius,
        center,
        angle=None,
        refine_times=None,
        mesh_size=0.15,
        gmsh_options=None,
    ):
        """
        Initializes a quarter-disc geometry definition.

        Parameters
        ----------
        radius : float
            Radius of the quarter disc.
        center : list or tuple of float
            Coordinates of the disc center as [x, y].
        angle : float, optional
            Partition angle in degrees. If omitted, no radial partition is added.
        refine_times : float, optional
            Refinement factor near the radial partition.
        mesh_size : float, optional
            Relative mesh-size factor used during mesh generation.
        gmsh_options : dict, optional
            Additional Gmsh options applied before mesh generation.
        """
        self.radius = radius
        self.center = center
        if angle:
            self.angle_rad = np.pi * angle / 180
        else:
            self.angle_rad = angle
        self.refine_times = refine_times
        self.mesh_size = mesh_size
        self.gmsh_options = gmsh_options

    def generateGmshModel(self, visualize_mesh=False):
        """
        Generates a quarter disc with an optional radial partition.

        Parameters
        ----------
        visualize_mesh : boolean
            A boolean value whether to open the mesh in the Gmsh GUI after generation (defaults to false).

        Returns
        -------
        gmsh_model: Object
            Gmsh model
        x_loc_p3: float or None
            X-coordinate of the partition point.
        y_loc_p3: float or None
            Y-coordinate of the partition point.
        """

        # Mesh size.
        lcar = self.mesh_size * self.radius

        # create gmsh model instance
        gmsh_model = gmsh.model

        # initialize gmsh
        gmsh.initialize(sys.argv)

        if self.gmsh_options:
            for command, value in self.gmsh_options.items():
                if type(value).__name__ == "str":
                    gmsh.option.setString(command, value)
                else:
                    gmsh.option.setNumber(command, value)

        x_loc_p3 = None
        y_loc_p3 = None

        gmsh_model.add("Rectangle")

        p0 = gmsh_model.geo.addPoint(self.center[0], self.center[1], 0, lcar, 1)
        p1 = gmsh_model.geo.addPoint(
            self.center[0] - self.radius, self.center[1], 0, lcar, 2
        )
        p2 = gmsh_model.geo.addPoint(
            self.center[0], self.center[1] - self.radius, 0, lcar, 3
        )
        if self.angle_rad:
            p3 = gmsh_model.geo.addPoint(
                self.radius * np.cos(self.angle_rad),
                self.radius * np.sin(self.angle_rad),
                0,
                lcar,
                4,
            )
            x_loc_p3 = self.radius * np.cos(self.angle_rad)
            y_loc_p3 = self.radius * np.sin(self.angle_rad)

        c1 = gmsh_model.geo.addLine(p0, p1)
        c2 = gmsh_model.geo.addLine(p2, p0)
        if self.angle_rad:
            c3 = gmsh_model.geo.addCircleArc(p1, p0, p3)
            c4 = gmsh_model.geo.addCircleArc(p3, p0, p2)

            gmsh_model.geo.addCurveLoop([c1, c2, c3, c4], 1)
        else:
            c3 = gmsh_model.geo.addCircleArc(p1, p0, p2)
            gmsh_model.geo.addCurveLoop([c1, c2, c3], 1)

        gmsh_model.geo.addPlaneSurface([1], 1)

        gmsh_model.geo.synchronize()

        if self.refine_times and self.angle_rad:
            gmsh_model.mesh.field.add("Distance", 1)
            gmsh_model.mesh.field.setNumbers(1, "CurvesList", [c4])
            gmsh_model.mesh.field.setNumber(1, "Sampling", 100)

            gmsh_model.mesh.field.add("Threshold", 2)
            gmsh_model.mesh.field.setNumber(2, "InField", 1)
            gmsh_model.mesh.field.setNumber(2, "SizeMin", lcar / self.refine_times)
            gmsh_model.mesh.field.setNumber(2, "SizeMax", lcar)
            gmsh_model.mesh.field.setNumber(2, "DistMin", self.radius / 10000)
            gmsh_model.mesh.field.setNumber(2, "DistMax", self.radius / 1000)

            gmsh_model.mesh.field.add("Min", 3)
            gmsh_model.mesh.field.setNumbers(3, "FieldsList", [2, 3])

            gmsh_model.mesh.field.setAsBackgroundMesh(3)

        # generate mesh
        gmsh_model.mesh.generate(2)

        if visualize_mesh:
            if "-nopopup" not in sys.argv:
                gmsh.fltk.run()

        return gmsh_model, x_loc_p3, y_loc_p3


class CirclewithHole(object):
    def __init__(
        self, center, inner_radius, outer_radius, mesh_size=0.15, gmsh_options=None
    ):
        """
        Initializes a circular annulus geometry definition.

        Parameters
        ----------
        center : list or tuple of float
            Coordinates of the annulus center as [x, y, z].
        inner_radius : float
            Radius of the inner circular hole.
        outer_radius : float
            Outer radius of the annulus.
        mesh_size : float, optional
            Relative mesh-size factor used during mesh generation.
        gmsh_options : dict, optional
            Additional Gmsh options applied before mesh generation.
        """
        self.center = center
        self.inner_radius = inner_radius
        self.outer_radius = outer_radius
        self.mesh_size = mesh_size
        self.gmsh_options = gmsh_options

    def generateGmshModel(self, visualize_mesh=False):
        """
        Generates a circle including a hole.

        Parameters
        ----------
        visualize_mesh : boolean
            A boolean value whether to open the mesh in the Gmsh GUI after generation (defaults to false).

        Returns
        -------
        gmsh_model: Object
            Gmsh model
        """

        # Parameters
        xc = self.center[0]
        yc = self.center[1]
        zc = self.center[2]
        r1 = self.inner_radius
        r2 = self.outer_radius

        # Mesh size.
        lcar = self.mesh_size * r1

        # create gmsh model instance
        gmsh_model = gmsh.model
        factory = gmsh_model.occ

        # initialize gmsh
        gmsh.initialize(sys.argv)

        gmsh.option.setNumber("Mesh.CharacteristicLengthMin", lcar)
        gmsh.option.setNumber("Mesh.CharacteristicLengthMax", lcar)

        if self.gmsh_options:
            for command, value in self.gmsh_options.items():
                if type(value).__name__ == "str":
                    gmsh.option.setString(command, value)
                else:
                    gmsh.option.setNumber(command, value)

        gmsh_model.add("CirclewithHole")

        # Actually allows for a filled ellipse.
        # create the small disk
        s1 = factory.addDisk(xc, yc, zc, r1, r1)
        # create the large disk
        s2 = factory.addDisk(xc, yc, zc, r2, r2)
        # subtract the small disk from the large one
        factory.cut([(2, s2)], [(2, s1)])
        # intersect it with the rectangle

        gmsh_model.occ.synchronize()

        # generate mesh
        gmsh_model.mesh.generate(2)

        if visualize_mesh:
            if "-nopopup" not in sys.argv:
                gmsh.fltk.run()

        return gmsh_model


class QuarterCirclewithHole(object):
    def __init__(
        self,
        center,
        inner_radius,
        outer_radius,
        mesh_size=0.15,
        gmsh_options=None,
        transfinite=False,
        n_radial=None,
        n_angular=None,
    ):
        """
        Initializes a quarter-circle annulus geometry definition.

        Parameters
        ----------
        center : list or tuple of float
            Coordinates of the annulus center as [x, y, z].
        inner_radius : float
            Radius of the inner circular hole.
        outer_radius : float
            Outer radius of the quarter annulus.
        mesh_size : float, optional
            Relative mesh-size factor used during mesh generation.
        gmsh_options : dict, optional
            Additional Gmsh options applied before mesh generation.
        transfinite : bool, optional
            Whether to generate a structured transfinite quadrilateral mesh.
        n_radial : int, optional
            Number of elements in the radial direction. Required when
            ``transfinite`` is true.
        n_angular : int, optional
            Number of elements in the circumferential direction. Required when
            ``transfinite`` is true.
        """
        self.center = center
        self.inner_radius = inner_radius
        self.outer_radius = outer_radius
        self.mesh_size = mesh_size
        self.gmsh_options = gmsh_options
        self.transfinite = transfinite
        self.n_radial = n_radial
        self.n_angular = n_angular

        if self.transfinite:
            if not isinstance(self.n_radial, int) or self.n_radial < 1:
                raise ValueError(
                    "n_radial must be a positive integer for transfinite meshing."
                )
            if not isinstance(self.n_angular, int) or self.n_angular < 1:
                raise ValueError(
                    "n_angular must be a positive integer for transfinite meshing."
                )

    def generateGmshModel(self, visualize_mesh=False):
        """
        Generates the quarter of a circle including a hole.

        Parameters
        ----------
        visualize_mesh : boolean
            A boolean value whether to open the mesh in the Gmsh GUI after generation (defaults to false).

        Returns
        -------
        gmsh_model: Object
            Gmsh model
        """
        # Parameters
        xc = self.center[0]
        yc = self.center[1]
        zc = self.center[2]
        r1 = self.inner_radius
        r2 = self.outer_radius

        # Mesh size.
        lcar = self.mesh_size * r1

        # create gmsh model instance
        gmsh_model = gmsh.model
        factory = gmsh_model.occ

        # initialize gmsh
        gmsh.initialize(sys.argv)

        gmsh.option.setNumber("Mesh.CharacteristicLengthMin", lcar)
        gmsh.option.setNumber("Mesh.CharacteristicLengthMax", lcar)

        if self.gmsh_options:
            for command, value in self.gmsh_options.items():
                if type(value).__name__ == "str":
                    gmsh.option.setString(command, value)
                else:
                    gmsh.option.setNumber(command, value)

        gmsh_model.add("QuarterCirclewithHole")

        # Actually allows for a filled ellipse.
        # create the small disk
        s1 = factory.addDisk(xc, yc, zc, r1, r1)
        # create the large disk
        s2 = factory.addDisk(xc, yc, zc, r2, r2)
        # create the rectangle
        s3 = factory.addRectangle(xc, yc, zc, r2, r2)
        # subtract the small disk from the large one
        s4, ss4 = factory.cut([(2, s2)], [(2, s1)])
        # intersect it with the rectangle
        quarter_annulus, _ = factory.intersect(s4, [(2, s3)])

        gmsh_model.occ.synchronize()

        if self.transfinite:
            surface_tags = [tag for dim, tag in quarter_annulus if dim == 2]
            if len(surface_tags) != 1:
                raise RuntimeError(
                    "Expected one surface for the quarter-annulus geometry, "
                    f"but found {len(surface_tags)}."
                )

            surface_tag = surface_tags[0]
            boundary_curves = gmsh_model.getBoundary([(2, surface_tag)], oriented=False)
            radial_curves = []
            angular_curves = []
            for dim, curve_tag in boundary_curves:
                curve_type = gmsh_model.getType(dim, curve_tag)
                if curve_type == "Line":
                    radial_curves.append(curve_tag)
                elif curve_type in {"Circle", "Ellipse"}:
                    angular_curves.append(curve_tag)

            if len(radial_curves) != 2 or len(angular_curves) != 2:
                raise RuntimeError(
                    "Expected two radial lines and two circular arcs for "
                    "transfinite quarter-annulus meshing."
                )

            for curve_tag in radial_curves:
                gmsh_model.mesh.setTransfiniteCurve(curve_tag, self.n_radial + 1)
            for curve_tag in angular_curves:
                gmsh_model.mesh.setTransfiniteCurve(curve_tag, self.n_angular + 1)

            gmsh_model.mesh.setTransfiniteSurface(surface_tag)
            gmsh_model.mesh.setRecombine(2, surface_tag)

        # generate mesh
        gmsh_model.mesh.generate(2)

        if visualize_mesh:
            if "-nopopup" not in sys.argv:
                gmsh.fltk.run()

        return gmsh_model


class RingQuarter(object):
    def __init__(
        self, center, inner_radius, outer_radius, mesh_size=0.15, gmsh_options=None
    ):
        """
        Initializes a quarter-ring geometry definition.

        Parameters
        ----------
        center : list or tuple of float
            Coordinates of the ring center as [x, y, z].
        inner_radius : float
            Inner radius of the ring.
        outer_radius : float
            Outer radius of the ring.
        mesh_size : float, optional
            Relative mesh-size factor used during mesh generation.
        gmsh_options : dict, optional
            Additional Gmsh options applied before mesh generation.
        """
        self.center = center
        self.inner_radius = inner_radius
        self.outer_radius = outer_radius
        self.mesh_size = mesh_size
        self.gmsh_options = gmsh_options

    def generateGmshModel(self, visualize_mesh=False):
        """
        Generates a quarter ring including a hole.

        Parameters
        ----------
        visualize_mesh : boolean
            A boolean value whether to open the mesh in the Gmsh GUI after generation (defaults to false).

        Returns
        -------
        gmsh_model: Object
            Gmsh model
        """
        # Parameters
        xc = self.center[0]
        yc = self.center[1]
        zc = self.center[2]
        r1 = self.inner_radius
        r2 = self.outer_radius

        # Mesh size.
        lcar = self.mesh_size * r1

        # create gmsh model instance
        gmsh_model = gmsh.model
        factory = gmsh_model.occ

        # initialize gmsh
        gmsh.initialize(sys.argv)

        gmsh.option.setNumber("Mesh.CharacteristicLengthMin", lcar)
        gmsh.option.setNumber("Mesh.CharacteristicLengthMax", lcar)

        if self.gmsh_options:
            for command, value in self.gmsh_options.items():
                if type(value).__name__ == "str":
                    gmsh.option.setString(command, value)
                else:
                    gmsh.option.setNumber(command, value)

        gmsh_model.add("QuarterCirclewithHole")

        # Actually allows for a filled ellipse.
        # create the small disk
        s1 = factory.addDisk(xc, yc, zc, r1, r1)
        # create the large disk
        s2 = factory.addDisk(xc, yc, zc, r2, r2)
        # create the rectangle
        s3 = factory.addRectangle(xc, yc, zc, -r2, -r2)
        # subtract the small disk from the large one
        s4, ss4 = factory.cut([(2, s2)], [(2, s1)])
        # intersect it with the rectangle
        factory.intersect(s4, [(2, s3)])

        gmsh_model.occ.synchronize()

        # generate mesh
        gmsh_model.mesh.generate(2)

        if visualize_mesh:
            if "-nopopup" not in sys.argv:
                gmsh.fltk.run()

        return gmsh_model


class RingHalf(object):
    def __init__(
        self, center, inner_radius, outer_radius, mesh_size=0.15, gmsh_options=None
    ):
        """
        Initializes a half-ring geometry definition.

        Parameters
        ----------
        center : list or tuple of float
            Coordinates of the ring center as [x, y, z].
        inner_radius : float
            Inner radius of the ring.
        outer_radius : float
            Outer radius of the ring.
        mesh_size : float, optional
            Relative mesh-size factor used during mesh generation.
        gmsh_options : dict, optional
            Additional Gmsh options applied before mesh generation.
        """
        self.center = center
        self.inner_radius = inner_radius
        self.outer_radius = outer_radius
        self.mesh_size = mesh_size
        self.gmsh_options = gmsh_options

    def generateGmshModel(self, visualize_mesh=False):
        """
        Generates a half ring including a hole.

        Parameters
        ----------
        visualize_mesh : boolean
            A boolean value whether to open the mesh in the Gmsh GUI after generation (defaults to false).

        Returns
        -------
        gmsh_model: Object
            Gmsh model
        """
        # Parameters
        xc = self.center[0]
        yc = self.center[1]
        zc = self.center[2]
        r1 = self.inner_radius
        r2 = self.outer_radius

        # Mesh size.
        lcar = self.mesh_size * r1

        # create gmsh model instance
        gmsh_model = gmsh.model
        factory = gmsh_model.occ

        # initialize gmsh
        gmsh.initialize(sys.argv)

        gmsh.option.setNumber("Mesh.CharacteristicLengthMin", lcar)
        gmsh.option.setNumber("Mesh.CharacteristicLengthMax", lcar)

        if self.gmsh_options:
            for command, value in self.gmsh_options.items():
                if type(value).__name__ == "str":
                    gmsh.option.setString(command, value)
                else:
                    gmsh.option.setNumber(command, value)

        gmsh_model.add("QuarterCirclewithHole")

        # Actually allows for a filled ellipse.
        # create the small disk
        s1 = factory.addDisk(xc, yc, zc, r1, r1)
        # create the large disk
        s2 = factory.addDisk(xc, yc, zc, r2, r2)
        # create the rectangle
        s3 = factory.addRectangle(xc + r2, yc, zc, -2 * r2, -2 * r2)
        # subtract the small disk from the large one
        s4, ss4 = factory.cut([(2, s2)], [(2, s1)])
        # intersect it with the rectangle
        factory.intersect(s4, [(2, s3)])

        gmsh_model.occ.synchronize()

        # generate mesh
        gmsh_model.mesh.generate(2)

        if visualize_mesh:
            if "-nopopup" not in sys.argv:
                gmsh.fltk.run()

        return gmsh_model


class Block_3D(object):
    def __init__(
        self, coord_left_corner, coord_right_corner, mesh_size=0.15, gmsh_options=None
    ):
        """
        Initializes a 3D block geometry definition.

        Parameters
        ----------
        coord_left_corner : list or tuple of float
            Coordinates of the lower-front-left corner as [x0, y0, z0].
        coord_right_corner : list or tuple of float
            Coordinates of the upper-back-right corner as [x1, y1, z1].
        mesh_size : float, optional
            Relative mesh-size factor used during mesh generation.
        gmsh_options : dict, optional
            Additional Gmsh options applied before mesh generation.
        """
        self.coord_left_corner = coord_left_corner
        self.coord_right_corner = coord_right_corner
        self.mesh_size = mesh_size
        self.gmsh_options = gmsh_options

    def generateGmshModel(self, visualize_mesh=False):
        """
        Generates a 3D block.

        Parameters
        ----------
        visualize_mesh : boolean
            A boolean value whether to open the mesh in the Gmsh GUI after generation (defaults to false).

        Returns
        -------
        gmsh_model: Object
            Gmsh model
        """

        # Parameters
        x0 = self.coord_left_corner[0]
        y0 = self.coord_left_corner[1]
        z0 = self.coord_left_corner[2]
        x1 = self.coord_right_corner[0]
        y1 = self.coord_right_corner[1]
        z1 = self.coord_right_corner[2]
        if x1 <= x0:
            raise ValueError(
                "coord_right_corner[0] must be greater than "
                f"coord_left_corner[0], got {x1} <= {x0}."
            )
        if y1 <= y0:
            raise ValueError(
                "coord_right_corner[1] must be greater than "
                f"coord_left_corner[1], got {y1} <= {y0}."
            )
        if z1 <= z0:
            raise ValueError(
                "coord_right_corner[2] must be greater than "
                f"coord_left_corner[2], got {z1} <= {z0}."
            )
        l = x1 - x0
        h = y1 - y0
        w = z1 - z0
        # Mesh size.
        lcar = self.mesh_size * min(h, l, w)

        # create gmsh model instance
        gmsh_model = gmsh.model
        factory = gmsh_model.occ

        # initialize gmsh
        gmsh.initialize(sys.argv)

        gmsh.option.setNumber("Mesh.CharacteristicLengthMin", lcar)
        gmsh.option.setNumber("Mesh.CharacteristicLengthMax", lcar)

        if self.gmsh_options:
            for command, value in self.gmsh_options.items():
                if type(value).__name__ == "str":
                    gmsh.option.setString(command, value)
                else:
                    gmsh.option.setNumber(command, value)

        gmsh_model.add("Box")

        factory.addBox(x0, y0, z0, l, h, w)

        gmsh_model.occ.synchronize()

        # generate mesh
        gmsh_model.mesh.generate(3)

        if visualize_mesh:
            if "-nopopup" not in sys.argv:
                gmsh.fltk.run()

        return gmsh_model


class Block_3D_hex(object):
    def __init__(self, origin, length, height, width, divisions, gmsh_options=None):
        """
        Initializes a 3D block with a structured hexahedral mesh.

        Parameters
        ----------
        origin : list or tuple of float
            Coordinates of the lower-front-left corner as [x0, y0, z0].
        length : float
            Block length in the x-direction.
        height : float
            Block height in the y-direction.
        width : float
            Block width in the z-direction.
        divisions : list or tuple of int
            Number of divisions along each axis as [nx, ny, nz].
        gmsh_options : dict, optional
            Additional Gmsh options applied before mesh generation.
        """
        self.origin = origin
        self.length = length
        self.height = height
        self.width = width
        self.divisions = divisions
        self.gmsh_options = gmsh_options

    def generateGmshModel(self, visualize_mesh=False):
        """
        Generates a 3D block with a structured hexahedral mesh.

        Parameters
        ----------
        visualize_mesh : boolean
            A boolean value whether to open the mesh in the Gmsh GUI after generation (defaults to false).

        Returns
        -------
        gmsh_model: Object
            Gmsh model
        """

        # Parameters
        x0, y0, z0 = self.origin

        l = self.length  # Length along x-axis
        h = self.height  # Length along y-axis
        w = self.width  # Length along z-axis

        nx, ny, nz = self.divisions  # Number of divisions along each axis

        # Create Gmsh model instance
        gmsh_model = gmsh.model
        factory = gmsh_model.occ

        # Initialize Gmsh
        gmsh.initialize()

        # Create box
        gmsh_model.add("Box")
        box = factory.addBox(x0, y0, z0, l, h, w)

        # Synchronize geometry
        gmsh_model.occ.synchronize()

        # Get entities for volumes, surfaces, and curves
        volumes = gmsh_model.getEntities(3)
        surfaces = gmsh_model.getEntities(2)
        curves = gmsh_model.getEntities(1)

        # Set transfinite lines to enforce structured mesh with different divisions on each axis
        gmsh.model.mesh.setTransfiniteCurve(curves[0][1], nz)
        gmsh.model.mesh.setTransfiniteCurve(curves[1][1], ny)
        gmsh.model.mesh.setTransfiniteCurve(curves[2][1], nz)
        gmsh.model.mesh.setTransfiniteCurve(curves[3][1], ny)
        gmsh.model.mesh.setTransfiniteCurve(curves[4][1], nz)
        gmsh.model.mesh.setTransfiniteCurve(curves[5][1], ny)
        gmsh.model.mesh.setTransfiniteCurve(curves[6][1], nz)
        gmsh.model.mesh.setTransfiniteCurve(curves[7][1], ny)
        gmsh.model.mesh.setTransfiniteCurve(curves[8][1], nx)
        gmsh.model.mesh.setTransfiniteCurve(curves[9][1], nx)
        gmsh.model.mesh.setTransfiniteCurve(curves[10][1], nx)
        gmsh.model.mesh.setTransfiniteCurve(curves[11][1], nx)

        # Apply transfinite meshing to all surfaces
        for surface in surfaces:
            gmsh_model.mesh.setTransfiniteSurface(surface[1])

        # Apply transfinite meshing to the volume
        for volume in volumes:
            gmsh_model.mesh.setTransfiniteVolume(volume[1])

        # Recombine surfaces to convert triangular elements to quadrilateral
        for surface in surfaces:
            gmsh_model.mesh.setRecombine(2, surface[1])

        # Recombine the volume to create hexahedral elements
        for volume in volumes:
            gmsh_model.mesh.setRecombine(3, volume[1])

        # Synchronize geometry
        gmsh_model.occ.synchronize()

        # Generate mesh
        gmsh_model.mesh.generate(3)

        if visualize_mesh:
            gmsh.fltk.run()

        return gmsh_model


class LShape_3D(object):
    """Generate a three-dimensional L-shaped domain by subtracting a box."""

    def __init__(
        self,
        coord_left_corner,
        coord_right_corner,
        coord_cut_left_corner,
        coord_cut_right_corner,
        mesh_size=0.125,
        gmsh_options=None,
    ):
        """Initialize the outer box, cutout box, and meshing configuration."""
        self.coord_left_corner = coord_left_corner
        self.coord_right_corner = coord_right_corner
        self.coord_cut_left_corner = coord_cut_left_corner
        self.coord_cut_right_corner = coord_cut_right_corner
        self.mesh_size = mesh_size
        self.gmsh_options = gmsh_options

    def generateGmshModel(self, visualize_mesh=False):
        """
        Generates an L-shaped 2D domain by creating a structured quad
        mesh on the outer rectangle and removing cutout elements.

        Parameters
        ----------
        visualize_mesh : boolean
            a boolean value to show the mesh using Gmsh or not
        Returns
        -------
        gmsh_model: Object
            gmsh model
        """

        # Parameters
        x0 = self.coord_left_corner[0]
        y0 = self.coord_left_corner[1]
        z0 = self.coord_left_corner[2]
        x1 = self.coord_right_corner[0]
        y1 = self.coord_right_corner[1]
        z1 = self.coord_right_corner[2]
        if x1 <= x0 or y1 <= y0 or z1 <= z0:
            raise ValueError(
                "The outer right corner must be greater than the outer left corner "
                "in every coordinate direction."
            )

        cut_x0 = self.coord_cut_left_corner[0]
        cut_y0 = self.coord_cut_left_corner[1]
        cut_z0 = self.coord_cut_left_corner[2]
        cut_x1 = self.coord_cut_right_corner[0]
        cut_y1 = self.coord_cut_right_corner[1]
        cut_z1 = self.coord_cut_right_corner[2]
        if cut_x1 <= cut_x0 or cut_y1 <= cut_y0 or cut_z1 <= cut_z0:
            raise ValueError(
                "The cutout right corner must be greater than the cutout left "
                "corner in every coordinate direction."
            )
        if (
            cut_x0 < x0
            or cut_y0 < y0
            or cut_z0 < z0
            or cut_x1 > x1
            or cut_y1 > y1
            or cut_z1 > z1
        ):
            raise ValueError("The cutout box must be contained in the outer box.")

        h = y1 - y0
        l = x1 - x0
        b = z1 - z0

        # Mesh size
        lcar = self.mesh_size * min(h, l, b)

        # create gmsh model instance
        gmsh_model = gmsh.model

        # initialize gmsh
        gmsh.initialize(sys.argv)

        gmsh.option.setNumber("Mesh.CharacteristicLengthMin", lcar)
        gmsh.option.setNumber("Mesh.CharacteristicLengthMax", lcar)

        if self.gmsh_options:
            for command, value in self.gmsh_options.items():
                if type(value).__name__ == "str":
                    gmsh.option.setString(command, value)
                else:
                    gmsh.option.setNumber(command, value)

        # gmsh.option.setNumber("Mesh.CharacteristicLengthFromCurvature", 1);

        gmsh_model.add("Lshape")

        gmsh_model.occ.addBox(x0, y0, z0, l, h, b, tag=1)
        gmsh_model.occ.addBox(
            cut_x0,
            cut_y0,
            cut_z0,
            cut_x1 - cut_x0,
            cut_y1 - cut_y0,
            cut_z1 - cut_z0,
            tag=2,
        )
        gmsh_model.occ.cut([(3, 1)], [(3, 2)], tag=3)
        gmsh_model.occ.synchronize()

        # generate mesh
        gmsh_model.mesh.generate(3)

        if visualize_mesh:
            if "-nopopup" not in sys.argv:
                gmsh.fltk.run()

        return gmsh_model


class RingQuarter3D(object):
    def __init__(
        self,
        center,
        inner_radius,
        outer_radius,
        thickness=0.1,
        mesh_size=0.15,
        num_elements=5,
        gmsh_options=None,
    ):
        """
        Initializes a 3D quarter-ring geometry definition.

        Parameters
        ----------
        center : list or tuple of float
            Coordinates of the ring center as [x, y, z].
        inner_radius : float
            Inner radius of the ring.
        outer_radius : float
            Outer radius of the ring.
        thickness : float, optional
            Extrusion thickness in the z-direction.
        mesh_size : float, optional
            Relative mesh-size factor used during mesh generation.
        num_elements : int, optional
            Number of elements through the extrusion thickness.
        gmsh_options : dict, optional
            Additional Gmsh options applied before mesh generation.
        """
        self.center = center
        self.inner_radius = inner_radius
        self.outer_radius = outer_radius
        self.mesh_size = mesh_size
        self.thickness = thickness
        self.num_elements = num_elements
        self.gmsh_options = gmsh_options

    def generateGmshModel(self, visualize_mesh=False):
        """
        Generates a 3D quarter ring including a hole.

        Parameters
        ----------
        visualize_mesh : boolean
            A boolean value whether to open the mesh in the Gmsh GUI after generation (defaults to false).

        Returns
        -------
        gmsh_model: Object
            Gmsh model
        """

        xc, yc, zc = self.center
        r1 = self.inner_radius
        r2 = self.outer_radius
        lcar = self.mesh_size * r1

        gmsh.initialize(sys.argv)
        gmsh_model = gmsh.model
        factory = gmsh_model.occ
        gmsh_model.add("QuarterRingWithHole")

        # Set mesh size
        gmsh.option.setNumber("Mesh.CharacteristicLengthMin", lcar)
        gmsh.option.setNumber("Mesh.CharacteristicLengthMax", lcar)
        gmsh.option.setNumber("Mesh.RecombineAll", 1)
        gmsh.option.setNumber("Mesh.SubdivisionAlgorithm", 1)

        if self.gmsh_options:
            for command, value in self.gmsh_options.items():
                if isinstance(value, str):
                    gmsh.option.setString(command, value)
                else:
                    gmsh.option.setNumber(command, value)

        # Construct 2D geometry: quarter ring with hole
        s_inner = factory.addDisk(xc, yc, zc, r1, r1)
        s_outer = factory.addDisk(xc, yc, zc, r2, r2)
        # add the rectangle
        rect = factory.addRectangle(xc, yc, zc, -r2, -r2)

        ring_surface, _ = factory.cut(
            [(2, s_outer)], [(2, s_inner)], removeObject=True, removeTool=True
        )
        quarter_ring, _ = factory.intersect(
            ring_surface, [(2, rect)], removeObject=True, removeTool=True
        )

        gmsh_model.occ.synchronize()

        # Recombine for quad mesh
        for s in quarter_ring:
            gmsh_model.mesh.setRecombine(2, s[1])

        # Extrude into 3D (along z-axis)
        thickness = self.thickness
        volumes = []
        for s in quarter_ring:
            extruded = factory.extrude(
                [s], 0, 0, thickness, numElements=[self.num_elements], recombine=True
            )
            volumes.extend([e for e in extruded if e[0] == 3])

        gmsh_model.occ.synchronize()

        # Generate 3D mesh
        gmsh_model.mesh.generate(3)

        if visualize_mesh:
            if "-nopopup" not in sys.argv:
                gmsh.fltk.run()

        return gmsh_model


class RingHalf3D(object):
    def __init__(
        self,
        center,
        inner_radius,
        outer_radius,
        thickness=0.1,
        mesh_size=0.15,
        num_elements=5,
        gmsh_options=None,
    ):
        """
        Initializes a 3D half-ring geometry definition.

        Parameters
        ----------
        center : list or tuple of float
            Coordinates of the ring center as [x, y, z].
        inner_radius : float
            Inner radius of the ring.
        outer_radius : float
            Outer radius of the ring.
        thickness : float, optional
            Extrusion thickness in the z-direction.
        mesh_size : float, optional
            Relative mesh-size factor used during mesh generation.
        num_elements : int, optional
            Number of elements through the extrusion thickness.
        gmsh_options : dict, optional
            Additional Gmsh options applied before mesh generation.
        """
        self.center = center
        self.inner_radius = inner_radius
        self.outer_radius = outer_radius
        self.mesh_size = mesh_size
        self.thickness = thickness
        self.num_elements = num_elements
        self.gmsh_options = gmsh_options

    def generateGmshModel(self, visualize_mesh=False):
        """
        Generates a 3D half ring including a hole.

        Parameters
        ----------
        visualize_mesh : boolean
            A boolean value whether to open the mesh in the Gmsh GUI after generation (defaults to false).

        Returns
        -------
        gmsh_model: Object
            Gmsh model
        """
        xc, yc, zc = self.center
        r1 = self.inner_radius
        r2 = self.outer_radius
        lcar = self.mesh_size * r1

        gmsh.initialize(sys.argv)
        gmsh_model = gmsh.model
        factory = gmsh_model.occ
        gmsh_model.add("QuarterRingWithHole")

        # Set mesh size
        gmsh.option.setNumber("Mesh.CharacteristicLengthMin", lcar)
        gmsh.option.setNumber("Mesh.CharacteristicLengthMax", lcar)
        gmsh.option.setNumber("Mesh.RecombineAll", 1)
        gmsh.option.setNumber("Mesh.SubdivisionAlgorithm", 1)

        if self.gmsh_options:
            for command, value in self.gmsh_options.items():
                if isinstance(value, str):
                    gmsh.option.setString(command, value)
                else:
                    gmsh.option.setNumber(command, value)

        # Construct 2D geometry: quarter ring with hole
        s_inner = factory.addDisk(xc, yc, zc, r1, r1)
        s_outer = factory.addDisk(xc, yc, zc, r2, r2)
        rect = factory.addRectangle(xc + r2, yc, zc, -2 * r2, -2 * r2)

        ring_surface, _ = factory.cut(
            [(2, s_outer)], [(2, s_inner)], removeObject=True, removeTool=True
        )
        quarter_ring, _ = factory.intersect(
            ring_surface, [(2, rect)], removeObject=True, removeTool=True
        )

        gmsh_model.occ.synchronize()

        # Recombine for quad mesh
        for s in quarter_ring:
            gmsh_model.mesh.setRecombine(2, s[1])

        # Extrude into 3D (along z-axis)
        thickness = self.thickness
        volumes = []
        for s in quarter_ring:
            extruded = factory.extrude(
                [s], 0, 0, thickness, numElements=[self.num_elements], recombine=True
            )
            volumes.extend([e for e in extruded if e[0] == 3])

        gmsh_model.occ.synchronize()

        # Generate 3D mesh
        gmsh_model.mesh.generate(3)

        if visualize_mesh:
            if "-nopopup" not in sys.argv:
                gmsh.fltk.run()

        return gmsh_model


class QuarterTorus3D(object):
    def __init__(
        self, center, major_radius, tube_radius, mesh_size=0.01, gmsh_options=None
    ):
        """
        Initializes a quarter-torus geometry definition.

        Parameters
        ----------
        center : list or tuple of float
            Coordinates of the torus center as [x, y, z].
        major_radius : float
            Distance from the torus center to the tube centerline.
        tube_radius : float
            Radius of the torus tube.
        mesh_size : float, optional
            Target mesh size used during mesh generation.
        gmsh_options : dict, optional
            Additional Gmsh options applied before mesh generation.
        """
        self.center = center  # [x, y, z]
        self.major_radius = major_radius  # Distance from center to tube center
        self.tube_radius = tube_radius  # Radius of tube
        self.mesh_size = mesh_size
        self.gmsh_options = gmsh_options

    def generateGmshModel(self, visualize_mesh=False):
        """
        Generates a quarter torus.

        Parameters
        ----------
        visualize_mesh : boolean
            A boolean value whether to open the mesh in the Gmsh GUI after generation (defaults to false).

        Returns
        -------
        gmsh_model: Object
            Gmsh model
        """
        xc, yc, zc = self.center
        R = self.major_radius
        r = self.tube_radius
        lcar = self.mesh_size

        gmsh.initialize(sys.argv)
        gmsh_model = gmsh.model
        factory = gmsh_model.occ
        gmsh_model.add("HalfTorus")

        # Apply mesh options
        gmsh.option.setNumber("Mesh.CharacteristicLengthMin", lcar)
        gmsh.option.setNumber("Mesh.CharacteristicLengthMax", lcar)

        if self.gmsh_options:
            for command, value in self.gmsh_options.items():
                if isinstance(value, str):
                    gmsh.option.setString(command, value)
                else:
                    gmsh.option.setNumber(command, value)

        # 1. Create full torus
        torus = factory.addTorus(xc, yc, zc, R, r, angle=np.pi / 2)
        factory.rotate(
            [(3, torus)], xc, yc, zc, 0, 0, 1, 2 * np.pi / 2
        )  # Rotate 90° CCW about Z

        # 2. Create a cutting box to keep only half
        cut_box = factory.addBox(xc - (R + r), yc - (R + r), zc, R + r, R + r, -r)

        # 3. Cut torus with box to get half-torus
        cut_volume, _ = factory.cut(
            [(3, torus)], [(3, cut_box)], removeObject=True, removeTool=True
        )

        # 4. Synchronize and generate mesh
        gmsh_model.occ.synchronize()
        gmsh_model.mesh.generate(3)

        if visualize_mesh:
            if "-nopopup" not in sys.argv:
                gmsh.fltk.run()

        return gmsh_model


class CooksCantilever3D(object):
    def __init__(
        self,
        origin=[0.0, 0.0, 0.0],
        length=0.048,
        web_height=0.044,
        load_height=0.016,
        thickness=0.001,
        divisions=[48, 16, 1],
        mesh_size=None,
        gmsh_options=None,
    ):
        """
        Initializes Cook's cantilever geometry definition in 3D.

        The geometry follows https://doi.org/10.1007/s11831-020-09477-3.
        Dimensions are in SI units.

        Parameters
        ----------
        origin : list or tuple of float, optional
            Coordinates of the beam origin as [x0, y0, z_mid].
        length : float, optional
            Beam length in the x-direction.
        web_height : float, optional
            Height of the left-side web.
        load_height : float, optional
            Additional height of the loaded end face.
        thickness : float, optional
            Beam thickness in the z-direction.
        divisions : list or tuple of int, optional
            Structured mesh divisions along [x, y, z].
        mesh_size : float, optional
            Target mesh size. If omitted, it is derived from dimensions and divisions.
        gmsh_options : dict, optional
            Additional Gmsh options applied before mesh generation.
        """
        self.origin = origin
        self.length = length
        self.web_height = web_height
        self.load_height = load_height
        self.thickness = thickness
        self.divisions = divisions
        self.mesh_size = mesh_size
        self.gmsh_options = gmsh_options

    def generateGmshModel(self, visualize_mesh=False):
        """
        Generates Cook's cantilever in 3D with a structured hexahedral mesh.

        The geometry follows https://doi.org/10.1007/s11831-020-09477-3.
        Dimensions are in SI units.

        Parameters
        ----------
        visualize_mesh : boolean
            A boolean value whether to open the mesh in the Gmsh GUI after generation (defaults to false).

        Returns
        -------
        gmsh_model: Object
            Gmsh model
        """
        nx, ny, nz = self.divisions
        x0, y0, z_mid = self.origin
        x1 = x0 + self.length
        y_web = y0 + self.web_height
        y_tip = y_web + self.load_height
        z0 = z_mid - self.thickness / 2

        lcar = self.mesh_size
        if lcar is None:
            lcar = min(self.length / nx, self.web_height / ny, self.thickness / nz)

        gmsh.initialize(sys.argv)
        gmsh_model = gmsh.model
        factory = gmsh_model.occ
        mesh = gmsh_model.mesh
        gmsh_model.add("CooksCantilever3D")

        gmsh.option.setNumber("Mesh.CharacteristicLengthMin", lcar)
        gmsh.option.setNumber("Mesh.CharacteristicLengthMax", lcar)
        gmsh.option.setNumber("Mesh.RecombineAll", 1)

        if self.gmsh_options:
            for command, value in self.gmsh_options.items():
                if isinstance(value, str):
                    gmsh.option.setString(command, value)
                else:
                    gmsh.option.setNumber(command, value)

        p1 = factory.addPoint(x0, y0, z0, lcar)
        p2 = factory.addPoint(x1, y_web, z0, lcar)
        p3 = factory.addPoint(x1, y_tip, z0, lcar)
        p4 = factory.addPoint(x0, y_web, z0, lcar)

        l1 = factory.addLine(p1, p2)
        l2 = factory.addLine(p2, p3)
        l3 = factory.addLine(p3, p4)
        l4 = factory.addLine(p4, p1)

        front = factory.addPlaneSurface([factory.addCurveLoop([-l4, -l3, -l2, -l1])])
        factory.extrude(
            [(2, front)], 0, 0, self.thickness, numElements=[nz], recombine=True
        )
        factory.synchronize()

        def curve_point_coords(curve_tag):
            """Returns the coordinates of the endpoints of a Gmsh curve."""
            point_tags = [
                point_tag
                for _, point_tag in gmsh_model.getBoundary(
                    [(1, curve_tag)], oriented=False, recursive=False
                )
            ]
            return [
                np.array(gmsh_model.getValue(0, point_tag, []))
                for point_tag in point_tags
            ]

        for _, curve in gmsh_model.getEntities(1):
            point_a, point_b = curve_point_coords(curve)
            delta = np.abs(point_b - point_a)

            if np.isclose(delta[2], self.thickness):
                mesh.setTransfiniteCurve(curve, nz + 1)
            elif np.isclose(delta[0], 0.0):
                mesh.setTransfiniteCurve(curve, ny + 1)
            else:
                mesh.setTransfiniteCurve(curve, nx + 1)

        for _, surface in gmsh_model.getEntities(2):
            mesh.setTransfiniteSurface(surface)
            mesh.setRecombine(2, surface)

        for _, volume in gmsh_model.getEntities(3):
            mesh.setTransfiniteVolume(volume)
            mesh.setRecombine(3, volume)

        mesh.generate(3)

        if visualize_mesh:
            if "-nopopup" not in sys.argv:
                gmsh.fltk.run()

        return gmsh_model


class SphereHalfHertzian(object):
    def __init__(self, radius=1.0, center=[0, 0, 0]):
        """
        Initializes a half-sphere Hertzian contact geometry definition.

        Parameters
        ----------
        radius : float, optional
            Radius of the sphere.
        center : list or tuple of float, optional
            Coordinates of the sphere center as [x, y, z].
        """
        self.radius = radius
        self.center = center

    def generateGmshModel(self, visualize_mesh=False):
        """
        Generates a half sphere for Hertzian contact.

        Parameters
        ----------
        visualize_mesh : boolean
            A boolean value whether to open the mesh in the Gmsh GUI after generation (defaults to false).

        Returns
        -------
        gmsh_model: Object
            Gmsh model
        """
        gmsh.initialize()
        gmsh.model.add("HalfSphere")

        model = gmsh.model
        occ = model.occ

        # Half sphere
        sphere = occ.addSphere(
            self.center[0],
            self.center[1],
            self.center[2],
            self.radius,
            angle1=0,
            angle2=np.pi / 2,
            angle3=2 * np.pi,
        )
        # Rotate it properly
        occ.rotate(
            [(3, sphere)],
            self.center[0],
            self.center[1],
            self.center[2],
            1,
            0,
            0,
            np.pi / 2,
        )

        # Synchronize CAD
        occ.synchronize()

        # Define mesh size field: Distance to sharp corner (origin)
        gmsh.model.mesh.field.add("Distance", 1)
        gmsh.model.mesh.field.setNumbers(1, "NodesList", [1])  # Node 1 = contact point
        gmsh.model.mesh.field.setNumber(1, "Sampling", 100)

        gmsh.model.mesh.field.add("Threshold", 2)
        gmsh.model.mesh.field.setNumber(2, "InField", 1)
        gmsh.model.mesh.field.setNumber(2, "SizeMin", 0.03 * self.radius)
        gmsh.model.mesh.field.setNumber(2, "SizeMax", 0.1 * self.radius)
        gmsh.model.mesh.field.setNumber(2, "DistMin", 0.4 * self.radius)
        gmsh.model.mesh.field.setNumber(2, "DistMax", 0.9 * self.radius)

        gmsh.model.mesh.field.setAsBackgroundMesh(2)

        # Generate 3D mesh
        gmsh.model.mesh.generate(3)

        if visualize_mesh:
            gmsh.fltk.run()

        return gmsh.model


class SphereEighthHertzian(object):
    def __init__(self, radius=1.0, center=[0, 0, 0]):
        """
        Initializes an eighth-sphere Hertzian contact geometry definition.

        Parameters
        ----------
        radius : float, optional
            Radius of the sphere.
        center : list or tuple of float, optional
            Coordinates of the sphere center as [x, y, z].
        """
        self.radius = radius
        self.center = center

    def generateGmshModel(self, visualize_mesh=False):
        """
        Generates an eighth sphere for Hertzian contact.

        Parameters
        ----------
        visualize_mesh : boolean
            A boolean value whether to open the mesh in the Gmsh GUI after generation (defaults to false).

        Returns
        -------
        gmsh_model: Object
            Gmsh model
        """
        gmsh.initialize()
        gmsh.model.add("EighthSphere")

        model = gmsh.model
        occ = model.occ

        # Full sphere
        sphere = occ.addSphere(
            self.center[0], self.center[1], self.center[2], self.radius
        )

        # Box to cut 1/8 (positive x, y, z)
        box = occ.addBox(0, 0, 0, self.radius, -self.radius, self.radius)

        # Intersect sphere with positive octant box
        tag = occ.intersect(
            [(3, sphere)], [(3, box)], removeObject=True, removeTool=True
        )[0][0]

        # Synchronize CAD
        occ.synchronize()

        # Define mesh size field: Distance to sharp corner (origin)
        gmsh.model.mesh.field.add("Distance", 1)
        gmsh.model.mesh.field.setNumbers(1, "NodesList", [3])  # Node 1 = origin corner
        gmsh.model.mesh.field.setNumber(1, "Sampling", 100)

        gmsh.model.mesh.field.add("Threshold", 2)
        gmsh.model.mesh.field.setNumber(2, "InField", 1)
        gmsh.model.mesh.field.setNumber(2, "SizeMin", 0.03 * self.radius)
        gmsh.model.mesh.field.setNumber(2, "SizeMax", 0.1 * self.radius)
        gmsh.model.mesh.field.setNumber(2, "DistMin", 0.4 * self.radius)
        gmsh.model.mesh.field.setNumber(2, "DistMax", 0.9 * self.radius)

        gmsh.model.mesh.field.add("Distance", 3)
        gmsh.model.mesh.field.setNumbers(3, "CurvesList", [1])
        gmsh.model.mesh.field.setNumber(3, "Sampling", 100)

        gmsh.model.mesh.field.add("Threshold", 4)
        gmsh.model.mesh.field.setNumber(4, "InField", 3)
        gmsh.model.mesh.field.setNumber(4, "SizeMin", 0.05 * self.radius)
        gmsh.model.mesh.field.setNumber(4, "SizeMax", 0.1 * self.radius)
        gmsh.model.mesh.field.setNumber(4, "DistMin", 0.2 * self.radius)
        gmsh.model.mesh.field.setNumber(4, "DistMax", 0.6 * self.radius)

        gmsh.model.mesh.field.add("Min", 5)
        gmsh.model.mesh.field.setNumbers(5, "FieldsList", [2, 4])

        gmsh.model.mesh.field.setAsBackgroundMesh(5)

        # Generate 3D mesh
        gmsh.model.mesh.generate(3)

        if visualize_mesh:
            gmsh.fltk.run()

        return gmsh.model


class Sphere_hertzian(object):
    def __init__(self, path):
        """
        Initializes a STEP-based Hertzian sphere geometry definition.

        Parameters
        ----------
        path : str
            Path to the STEP file to import.
        """
        self.path = path

    def generateGmshModel(self, visualize_mesh=False):
        """
        Generates a Hertzian sphere mesh from a STEP geometry.

        Parameters
        ----------
        visualize_mesh : boolean
            A boolean value whether to open the mesh in the Gmsh GUI after generation (defaults to false).

        Returns
        -------
        gmsh_model: Object
            Gmsh model
        """
        # Initialize Gmsh
        gmsh.initialize()

        # Create Gmsh model instance
        gmsh_model = gmsh.model
        # Create a new model
        gmsh_model.add("Sphere_hertzian")

        # Import the STEP file
        gmsh_model.occ.importShapes(self.path)

        # Synchronize the CAD model with Gmsh
        gmsh_model.occ.synchronize()

        # Identify the bottom edges (curves) and increase the number of divisions
        # You can retrieve curve (edge) IDs and set the desired number of seeds (divisions)
        curves = gmsh_model.getEntities(dim=1)
        # print("Curves:", curves)  # List the curves (edges) to identify the ones at the bottom

        # Set more divisions on the bottom curves
        # Replace curve IDs with the actual curve IDs from the geometry
        # To find correct edges: just visualize it
        for curve_id in [8, 10, 11, 15]:
            gmsh.model.mesh.setTransfiniteCurve(curve_id, 8)
        for curve_id in [2, 7, 9]:
            gmsh.model.mesh.setTransfiniteCurve(curve_id, 5)
        for curve_id in [3, 12, 14]:
            gmsh.model.mesh.setTransfiniteCurve(curve_id, 20)

        # Synchronize geometry
        gmsh_model.occ.synchronize()

        # Generate mesh
        gmsh_model.mesh.generate(3)

        if visualize_mesh:
            gmsh.fltk.run()

        return gmsh_model


class Sphere_hertzian_reverted(object):
    def __init__(self, path):
        """
        Initializes a reverted STEP-based Hertzian sphere geometry definition.

        Parameters
        ----------
        path : str
            Path to the STEP file to import.
        """
        self.path = path

    def generateGmshModel(self, visualize_mesh=False):
        """
        Generates a reverted Hertzian sphere mesh from a STEP geometry.

        Parameters
        ----------
        visualize_mesh : boolean
            A boolean value whether to open the mesh in the Gmsh GUI after generation (defaults to false).

        Returns
        -------
        gmsh_model: Object
            Gmsh model
        """
        # Initialize Gmsh
        gmsh.initialize()

        # Create Gmsh model instance
        gmsh_model = gmsh.model
        # Create a new model
        gmsh_model.add("Sphere_hertzian")

        # Import the STEP file
        gmsh_model.occ.importShapes(self.path)

        # Synchronize the CAD model with Gmsh
        gmsh_model.occ.synchronize()

        # Identify the bottom edges (curves) and increase the number of divisions
        # You can retrieve curve (edge) IDs and set the desired number of seeds (divisions)
        curves = gmsh_model.getEntities(dim=1)

        # Set more divisions on the bottom curves
        # Replace curve IDs with the actual curve IDs from the geometry
        # To find correct edges: just visualize it
        for curve_id in [6, 7, 8, 9]:
            gmsh.model.mesh.setTransfiniteCurve(curve_id, 20)
        for curve_id in [1, 4, 14]:
            gmsh.model.mesh.setTransfiniteCurve(curve_id, 5)
        for curve_id in [5, 12, 16]:
            gmsh.model.mesh.setTransfiniteCurve(curve_id, 30)

        # Synchronize geometry
        gmsh_model.occ.synchronize()

        # Generate mesh
        gmsh_model.mesh.generate(3)

        if visualize_mesh:
            gmsh.fltk.run()

        return gmsh_model


class Half_sphere_hertzian(object):
    def __init__(self, path):
        """
        Initializes a STEP-based half-sphere Hertzian geometry definition.

        Parameters
        ----------
        path : str
            Path to the STEP file to import.
        """
        self.path = path

    def generateGmshModel(self, visualize_mesh=False):
        """
        Generates a half-sphere Hertzian mesh from a STEP geometry.

        Parameters
        ----------
        visualize_mesh : boolean
            A boolean value whether to open the mesh in the Gmsh GUI after generation (defaults to false).

        Returns
        -------
        gmsh_model: Object
            Gmsh model
        """
        # Initialize Gmsh
        gmsh.initialize()

        # Create Gmsh model instance
        gmsh_model = gmsh.model
        # Create a new model
        gmsh_model.add("Sphere_hertzian")

        # Import the STEP file
        gmsh_model.occ.importShapes(self.path)

        # Synchronize the CAD model with Gmsh
        gmsh_model.occ.synchronize()

        # Identify the bottom edges (curves) and increase the number of divisions
        # You can retrieve curve (edge) IDs and set the desired number of seeds (divisions)
        curves = gmsh_model.getEntities(dim=1)

        # Set more divisions on the bottom curves
        # Replace curve IDs with the actual curve IDs from the geometry
        # To find correct edges: just visualize it
        for curve_id in [2, 3, 5, 6, 12, 14]:
            gmsh.model.mesh.setTransfiniteCurve(curve_id, 5)
        for curve_id in [4, 13]:
            gmsh.model.mesh.setTransfiniteCurve(curve_id, 10)
        for curve_id in [7, 8]:
            gmsh.model.mesh.setTransfiniteCurve(curve_id, 15)

        # Synchronize geometry
        gmsh_model.occ.synchronize()

        # Generate mesh
        gmsh_model.mesh.generate(3)

        if visualize_mesh:
            gmsh.fltk.run()

        return gmsh_model


class Half_sphere_hertzian2(object):
    def __init__(self, path):
        """
        Initializes a second STEP-based half-sphere Hertzian geometry definition.

        Parameters
        ----------
        path : str
            Path to the STEP file to import.
        """
        self.path = path

    def generateGmshModel(self, visualize_mesh=False):
        """
        Generates a second half-sphere Hertzian mesh from a STEP geometry.

        Parameters
        ----------
        visualize_mesh : boolean
            A boolean value whether to open the mesh in the Gmsh GUI after generation (defaults to false).

        Returns
        -------
        gmsh_model: Object
            Gmsh model
        """
        # Initialize Gmsh
        gmsh.initialize()

        # Create Gmsh model instance
        gmsh_model = gmsh.model
        # Create a new model
        gmsh_model.add("Sphere_hertzian")

        # Import the STEP file
        gmsh_model.occ.importShapes(self.path)

        # Synchronize the CAD model with Gmsh
        gmsh_model.occ.synchronize()

        # Identify the bottom edges (curves) and increase the number of divisions
        # You can retrieve curve (edge) IDs and set the desired number of seeds (divisions)
        curves = gmsh_model.getEntities(dim=1)

        # Set more divisions on the bottom curves
        # Replace curve IDs with the actual curve IDs from the geometry
        # To find correct edges: just visualize it
        for curve_id in [2, 10, 15, 29, 5, 6, 18, 19, 31, 32, 40, 41]:
            gmsh.model.mesh.setTransfiniteCurve(curve_id, 10)
        for curve_id in [3, 7, 30, 14]:
            gmsh.model.mesh.setTransfiniteCurve(curve_id, 15)

        # Synchronize geometry
        gmsh_model.occ.synchronize()

        # Generate mesh
        gmsh_model.mesh.generate(3)

        if visualize_mesh:
            gmsh.fltk.run()

        return gmsh_model


class Cylinder_hertzian(object):
    def __init__(self, path):
        """
        Initializes a STEP-based Hertzian cylinder geometry definition.

        Parameters
        ----------
        path : str
            Path to the STEP file to import.
        """
        self.path = path

    def generateGmshModel(self, visualize_mesh=False):
        """
        Generates a Hertzian cylinder mesh from a STEP geometry.

        Parameters
        ----------
        visualize_mesh : boolean
            A boolean value whether to open the mesh in the Gmsh GUI after generation (defaults to false).

        Returns
        -------
        gmsh_model: Object
            Gmsh model
        """
        # Initialize Gmsh
        gmsh.initialize()

        # Create Gmsh model instance
        gmsh_model = gmsh.model
        # Create a new model
        gmsh_model.add("Sphere_hertzian")

        # Import the STEP file
        gmsh_model.occ.importShapes(self.path)

        # Synchronize the CAD model with Gmsh
        gmsh_model.occ.synchronize()

        # Identify the bottom edges (curves) and increase the number of divisions
        # You can retrieve curve (edge) IDs and set the desired number of seeds (divisions)
        curves = gmsh_model.getEntities(dim=1)

        # Set more divisions on the bottom curves
        # Replace curve IDs with the actual curve IDs from the geometry
        for curve_id in [7, 9]:
            gmsh.model.mesh.setTransfiniteCurve(curve_id, 15)
        for curve_id in [14, 18]:
            gmsh.model.mesh.setTransfiniteCurve(curve_id, 8)
        gmsh.model.mesh.setTransfiniteCurve(8, 40)
        gmsh.model.mesh.setTransfiniteCurve(6, 25)
        for curve_id in [2, 16]:
            gmsh.model.mesh.setTransfiniteCurve(curve_id, 15)

        # Synchronize geometry
        gmsh_model.occ.synchronize()

        # Generate mesh
        gmsh_model.mesh.generate(3)

        if visualize_mesh:
            gmsh.fltk.run()

        return gmsh_model


class CylinderCan(object):
    def __init__(
        self,
        inner_radius,
        outer_radius,
        height,
        n_circumference,
        n_height,
        center_bottom=[0, 0, 0],
        axis=[0, 1, 0],
        gmsh_options=None,
    ):
        """
        Initializes a structured hollow-cylinder geometry definition.

        The geometry follows example 7.10.1 in http://elib.uni-stuttgart.de/handle/11682/210.
        Dimensions are in SI units.

        Parameters
        ----------
        inner_radius : float
            Inner radius of the hollow cylinder.
        outer_radius : float
            Outer radius of the hollow cylinder.
        height : float
            Cylinder height along the extrusion axis.
        n_circumference : int
            Number of mesh divisions along the circular curves.
        n_height : int
            Number of mesh divisions along the cylinder height.
        center_bottom : list or tuple of float, optional
            Coordinates of the bottom center as [x, y, z].
        axis : list or tuple of float, optional
            Extrusion-axis direction vector as [x, y, z].
        gmsh_options : dict, optional
            Additional Gmsh options applied before mesh generation.
        """
        self.inner_radius = inner_radius
        self.outer_radius = outer_radius
        self.height = height
        self.center_bottom = center_bottom
        self.axis = axis
        self.n_circumference = n_circumference
        self.n_height = n_height
        self.gmsh_options = gmsh_options

    def generateGmshModel(self, visualize_mesh=False):
        """
        Generates a structured hollow cylinder.

        The geometry follows example 7.10.1 in http://elib.uni-stuttgart.de/handle/11682/210.
        Dimensions are in SI units.

        Parameters
        ----------
        visualize_mesh : boolean
            A boolean value whether to open the mesh in the Gmsh GUI after generation (defaults to false).

        Returns
        -------
        gmsh_model: Object
            Gmsh model
        """
        gmsh.initialize()
        gmsh.model.add("StructuredHollowCylinder")

        if self.gmsh_options:
            for key, value in self.gmsh_options.items():
                gmsh.option.setNumber(key, value)

        model = gmsh.model
        occ = model.occ
        x0, y0, z0 = self.center_bottom
        ri = self.inner_radius
        ro = self.outer_radius

        ax, ay, az = self.axis
        norm = np.sqrt(ax**2 + ay**2 + az**2)

        if norm == 0:
            raise ValueError("axis vector must not be zero")

        ax /= norm
        ay /= norm
        az /= norm
        axis = [ax, ay, az]

        dx = self.height * ax
        dy = self.height * ay
        dz = self.height * az

        # Full inner and outer circular curves
        inner_circle = occ.addCircle(x0, y0, z0, ri, zAxis=axis)
        outer_circle = occ.addCircle(x0, y0, z0, ro, zAxis=axis)
        outer_loop = occ.addCurveLoop([outer_circle])
        inner_loop = occ.addCurveLoop([inner_circle])
        annulus = occ.addPlaneSurface([outer_loop, inner_loop])
        occ.synchronize()
        gmsh.model.mesh.setTransfiniteCurve(inner_circle, self.n_circumference)
        gmsh.model.mesh.setTransfiniteCurve(outer_circle, self.n_circumference)
        gmsh.model.mesh.setRecombine(2, annulus)
        # Extrude along chosen axis
        occ.extrude(
            [(2, annulus)], dx, dy, dz, numElements=[self.n_height], recombine=True
        )
        occ.synchronize()

        gmsh.model.mesh.generate(3)
        if visualize_mesh:
            gmsh.fltk.run()

        return gmsh.model


class leguan_bridge_quarter(object):
    def __init__(
        self,
        step_1_length_x=0.192,
        step_2_length_x=0.029,
        target_total_length_x=13.0,
        wedge_length_y=0.045,
        step_1_angle_deg=3.5,
        step_2_angle_deg=22.0,
        y_min_coordinate=0.013,
        z_origin_at_current_z=0.001,
        thickness=0.001,
        plate_length_x=0.006,
        plate_thickness_z=0.001,
        side_plate_width_y=0.006,
        far_xz_plate_shift_to_y0=0.0015,
        c_section_extension_thickness_y=0.003,
        c_section_extension_height_z=0.0075,
        c_section_top_thickness_z=0.002,
        c_section_side_extrusion_x_range=(0.022, 0.026),
        c_section_side_extrusion_z_range=(0.015, 0.021),
        rectangular_side_extrusion_center_x=0.133,
        rectangular_side_extrusion_center_z=0.014,
        rectangular_side_extrusion_size=0.0015,
        side_plate_connection_length_x=0.075,
        side_plate_z_min=0.001,
        side_plate_z_max=0.0025,
        x_normal_plate_x_ranges=((0.024, 0.025), (0.066, 0.067), (0.107, 0.108)),
        x_normal_plate_to_lower_plate_x_range=(0.147, 0.148),
        x_normal_plate_height_z=0.009,
        base_mesh_size=0.0055,
        gmsh_options=None,
    ):
        """
        Initializes the quarter geometry definition of the Leguan tank bridge.

        Parameters
        ----------
        step_1_length_x : float, optional
            Length of the first wedge segment in the x-direction.
        step_2_length_x : float, optional
            Length of the second wedge segment in the x-direction.
        target_total_length_x : float, optional
            Target total bridge length used to scale the generated geometry.
        wedge_length_y : float, optional
            Width of the main wedge in the y-direction.
        step_1_angle_deg : float, optional
            Inclination angle of the first wedge segment in degrees.
        step_2_angle_deg : float, optional
            Inclination angle of the second wedge segment in degrees.
        y_min_coordinate : float, optional
            Minimum y-coordinate used to position the wedge.
        z_origin_at_current_z : float, optional
            Vertical offset used to place the wedge origin.
        thickness : float, optional
            Wall thickness used for shell and web features.
        plate_length_x : float, optional
            Length of the end plate in the x-direction.
        plate_thickness_z : float, optional
            Thickness of the end plate in the z-direction.
        side_plate_width_y : float, optional
            Width of each side plate in the y-direction.
        far_xz_plate_shift_to_y0 : float, optional
            Offset of the far x-z web plate toward the minimum y-coordinate.
        c_section_extension_thickness_y : float, optional
            Thickness of the C-section extension in the y-direction.
        c_section_extension_height_z : float, optional
            Height of the C-section extension in the z-direction.
        c_section_top_thickness_z : float, optional
            Thickness of the C-section top plate in the z-direction.
        c_section_side_extrusion_x_range : tuple of float, optional
            Start and end x-coordinates of the C-section side extrusion.
        c_section_side_extrusion_z_range : tuple of float, optional
            Start and end z-coordinates of the C-section side extrusion.
        rectangular_side_extrusion_center_x : float, optional
            Center x-coordinate of the rectangular side extrusion.
        rectangular_side_extrusion_center_z : float, optional
            Center z-coordinate of the rectangular side extrusion.
        rectangular_side_extrusion_size : float, optional
            Side length of the rectangular side extrusion.
        side_plate_connection_length_x : float, optional
            Length of the side-plate connection region in the x-direction.
        side_plate_z_min : float, optional
            Minimum z-coordinate of the side plates relative to the geometry origin.
        side_plate_z_max : float, optional
            Maximum z-coordinate of the side plates relative to the geometry origin.
        x_normal_plate_x_ranges : tuple of tuple of float, optional
            X-coordinate ranges for plates normal to the x-direction.
        x_normal_plate_to_lower_plate_x_range : tuple of float, optional
            X-coordinate range for the connector plate to the lower plate.
        x_normal_plate_height_z : float, optional
            Height of the x-normal plates in the z-direction.
        base_mesh_size : float, optional
            Base mesh size before applying the geometry scaling factor.
        gmsh_options : dict, optional
            Additional Gmsh options merged with the default bridge meshing options.
        """
        self.step_1_length_x = step_1_length_x
        self.step_2_length_x = step_2_length_x
        self.target_total_length_x = target_total_length_x
        self.wedge_length_y = wedge_length_y
        self.step_1_angle_deg = step_1_angle_deg
        self.step_2_angle_deg = step_2_angle_deg
        self.y_min_coordinate = y_min_coordinate
        self.z_origin_at_current_z = z_origin_at_current_z
        self.thickness = thickness
        self.plate_length_x = plate_length_x
        self.plate_thickness_z = plate_thickness_z
        self.side_plate_width_y = side_plate_width_y
        self.far_xz_plate_shift_to_y0 = far_xz_plate_shift_to_y0
        self.c_section_extension_thickness_y = c_section_extension_thickness_y
        self.c_section_extension_height_z = c_section_extension_height_z
        self.c_section_top_thickness_z = c_section_top_thickness_z
        self.c_section_side_extrusion_x_range = c_section_side_extrusion_x_range
        self.c_section_side_extrusion_z_range = c_section_side_extrusion_z_range
        self.rectangular_side_extrusion_center_x = rectangular_side_extrusion_center_x
        self.rectangular_side_extrusion_center_z = rectangular_side_extrusion_center_z
        self.rectangular_side_extrusion_size = rectangular_side_extrusion_size
        self.side_plate_connection_length_x = side_plate_connection_length_x
        self.side_plate_z_min = side_plate_z_min
        self.side_plate_z_max = side_plate_z_max
        self.x_normal_plate_x_ranges = x_normal_plate_x_ranges
        self.x_normal_plate_to_lower_plate_x_range = (
            x_normal_plate_to_lower_plate_x_range
        )
        self.x_normal_plate_height_z = x_normal_plate_height_z
        self.base_mesh_size = base_mesh_size
        self.gmsh_options = {"Mesh.Algorithm3D": 10}
        if gmsh_options:
            self.gmsh_options.update(gmsh_options)

    def _add_wedge(self, origin, length_y, mesh_size):
        """Adds a wedge volume by extruding a sloped x-z profile along the y-direction."""
        x0, y0, z0 = origin
        half_y = 0.5 * length_y
        y_min = y0 - half_y

        x1 = x0 + self.step_1_length_x
        x2 = x1 + self.step_2_length_x
        step_1_drop = self.step_1_length_x * np.tan(np.radians(self.step_1_angle_deg))
        step_2_drop = self.step_2_length_x * np.tan(np.radians(self.step_2_angle_deg))
        z1 = z0 + step_2_drop
        z2 = z0 + step_1_drop + step_2_drop

        points = [
            gmsh.model.occ.addPoint(x0, y_min, z0, mesh_size),
            gmsh.model.occ.addPoint(x1, y_min, z0, mesh_size),
            gmsh.model.occ.addPoint(x2, y_min, z0, mesh_size),
            gmsh.model.occ.addPoint(x1, y_min, z1, mesh_size),
            gmsh.model.occ.addPoint(x0, y_min, z2, mesh_size),
        ]

        lines = [
            gmsh.model.occ.addLine(start, end)
            for start, end in zip(points, points[1:] + points[:1])
        ]

        profile_loop = gmsh.model.occ.addCurveLoop(lines)
        profile_surface = gmsh.model.occ.addPlaneSurface([profile_loop])
        extruded_entities = gmsh.model.occ.extrude(
            [(2, profile_surface)], 0, length_y, 0
        )

        return next(tag for dim, tag in extruded_entities if dim == 3)

    def _wedge_top_z(self, x, origin):
        """Evaluates the wedge top z-coordinate at a given x-coordinate."""
        x0, _, z0 = origin
        x1 = x0 + self.step_1_length_x
        z1 = z0 + self.step_2_length_x * np.tan(np.radians(self.step_2_angle_deg))
        z2 = z1 + self.step_1_length_x * np.tan(np.radians(self.step_1_angle_deg))

        if x <= x1:
            return z2 + (z1 - z2) * (x - x0) / self.step_1_length_x

        return z1 + (z0 - z1) * (x - x1) / self.step_2_length_x

    def _add_side_plate(
        self,
        x_start,
        x_end,
        y_start,
        length_y,
        z_min,
        z_max,
        top_origin,
        mesh_size,
    ):
        """Adds a side-plate volume clipped to the wedge top profile."""
        eps = 1e-12
        x1 = top_origin[0] + self.step_1_length_x
        x_coordinates = [x_start, x_end]
        if x_start < x1 < x_end:
            x_coordinates.append(x1)

        x_segments = sorted(x_coordinates)
        for level in [z_min, z_max]:
            for xa, xb in zip(x_segments, x_segments[1:]):
                za = self._wedge_top_z(xa, top_origin)
                zb = self._wedge_top_z(xb, top_origin)
                if (za - level) * (zb - level) < -eps:
                    x_coordinates.append(xa + (level - za) * (xb - xa) / (zb - za))

        upper_points = []
        for x in sorted(set(x_coordinates)):
            top_z = self._wedge_top_z(x, top_origin)
            if top_z >= z_min - eps:
                if abs(top_z - z_min) <= eps:
                    top_z = z_min
                if abs(top_z - z_max) <= eps:
                    top_z = z_max
                upper_points.append((x, min(z_max, max(z_min, top_z))))

        profile_points = [(upper_points[0][0], z_min), (upper_points[-1][0], z_min)]
        for x, z in reversed(upper_points):
            profile_points.append((x, z))

        filtered_profile_points = []
        for x, z in profile_points:
            if not filtered_profile_points:
                filtered_profile_points.append((x, z))
                continue

            last_x, last_z = filtered_profile_points[-1]
            if abs(x - last_x) > eps or abs(z - last_z) > eps:
                filtered_profile_points.append((x, z))

        if (
            len(filtered_profile_points) > 1
            and abs(filtered_profile_points[0][0] - filtered_profile_points[-1][0])
            <= eps
            and abs(filtered_profile_points[0][1] - filtered_profile_points[-1][1])
            <= eps
        ):
            filtered_profile_points.pop()

        point_tags = [
            gmsh.model.occ.addPoint(x, y_start, z, mesh_size)
            for x, z in filtered_profile_points
        ]
        line_tags = [
            gmsh.model.occ.addLine(start, end)
            for start, end in zip(point_tags, point_tags[1:] + point_tags[:1])
        ]

        profile_loop = gmsh.model.occ.addCurveLoop(line_tags)
        profile_surface = gmsh.model.occ.addPlaneSurface([profile_loop])
        extruded_entities = gmsh.model.occ.extrude(
            [(2, profile_surface)], 0, length_y, 0
        )

        return next(tag for dim, tag in extruded_entities if dim == 3)

    def _add_x_normal_plate(
        self,
        x_start,
        x_end,
        y_start,
        length_y,
        base_origin,
        mesh_size,
        height_z=None,
        z_min=None,
    ):
        """Adds a plate normal to the x-direction and extrudes it along the y-direction."""
        z_start_max = self._wedge_top_z(x_start, base_origin)
        z_end_max = self._wedge_top_z(x_end, base_origin)

        if z_min is None:
            z_start_min = z_start_max - height_z
            z_end_min = z_end_max - height_z
        else:
            z_start_min = z_min
            z_end_min = z_min

        points = [
            gmsh.model.occ.addPoint(x_start, y_start, z_start_min, mesh_size),
            gmsh.model.occ.addPoint(x_end, y_start, z_end_min, mesh_size),
            gmsh.model.occ.addPoint(x_end, y_start, z_end_max, mesh_size),
            gmsh.model.occ.addPoint(x_start, y_start, z_start_max, mesh_size),
        ]
        lines = [
            gmsh.model.occ.addLine(start, end)
            for start, end in zip(points, points[1:] + points[:1])
        ]

        profile_loop = gmsh.model.occ.addCurveLoop(lines)
        profile_surface = gmsh.model.occ.addPlaneSurface([profile_loop])
        extruded_entities = gmsh.model.occ.extrude(
            [(2, profile_surface)], 0, length_y, 0
        )

        return next(tag for dim, tag in extruded_entities if dim == 3)

    def generateGmshModel(self, visualize_mesh=False):
        """
        Generates the quarter geometry of the Leguan tank bridge.

        Parameters
        ----------
        visualize_mesh : boolean
            A boolean value whether to open the mesh in the Gmsh GUI after generation (defaults to false).

        Returns
        -------
        gmsh_model: Object
            Gmsh model
        slope_corner_points : numpy.ndarray
            Coordinates of points 1, 21, 27, 37, 36, and 2 (corner points of slopes) after scaling.
        seating_corner_points : numpy.ndarray
            Coordinates of points 25, 26, 91, and 90 (corner points of bottom seating) after scaling.
        """
        step_1_length_x = self.step_1_length_x
        step_2_length_x = self.step_2_length_x
        geometry_scale = self.target_total_length_x / (
            step_1_length_x + step_2_length_x
        )
        wedge_length_y = self.wedge_length_y
        y_min_coordinate = self.y_min_coordinate
        z_origin_at_current_z = self.z_origin_at_current_z
        origin = [
            0.0,
            y_min_coordinate + 0.5 * wedge_length_y,
            -z_origin_at_current_z,
        ]
        thickness = self.thickness
        plate_length_x = self.plate_length_x
        plate_thickness_z = self.plate_thickness_z
        side_plate_width_y = self.side_plate_width_y
        far_xz_plate_shift_to_y0 = self.far_xz_plate_shift_to_y0
        c_section_extension_thickness_y = self.c_section_extension_thickness_y
        c_section_extension_height_z = self.c_section_extension_height_z
        c_section_top_thickness_z = self.c_section_top_thickness_z
        c_section_side_extrusion_x_range = self.c_section_side_extrusion_x_range
        c_section_side_extrusion_z_range = self.c_section_side_extrusion_z_range
        rectangular_side_extrusion_center_x = self.rectangular_side_extrusion_center_x
        rectangular_side_extrusion_center_z = self.rectangular_side_extrusion_center_z
        rectangular_side_extrusion_size = self.rectangular_side_extrusion_size
        side_plate_connection_length_x = self.side_plate_connection_length_x
        side_plate_z_min = self.side_plate_z_min
        side_plate_z_max = self.side_plate_z_max
        x_normal_plate_x_ranges = self.x_normal_plate_x_ranges
        x_normal_plate_to_lower_plate_x_range = (
            self.x_normal_plate_to_lower_plate_x_range
        )
        x_normal_plate_height_z = self.x_normal_plate_height_z
        mesh_size = self.base_mesh_size * geometry_scale

        gmsh.initialize(sys.argv)
        gmsh_model = gmsh.model
        gmsh_model.add("leguan_bridge_quarter")
        gmsh.option.setNumber("Mesh.CharacteristicLengthMin", mesh_size)
        gmsh.option.setNumber("Mesh.CharacteristicLengthMax", mesh_size)

        if self.gmsh_options:
            for command, value in self.gmsh_options.items():
                if isinstance(value, str):
                    gmsh.option.setString(command, value)
                else:
                    gmsh.option.setNumber(command, value)

        geometry_length_y = wedge_length_y
        geometry_origin = origin
        outer_origin = [
            geometry_origin[0],
            geometry_origin[1],
            geometry_origin[2] + thickness,
        ]
        outer_volume = self._add_wedge(
            outer_origin,
            geometry_length_y,
            mesh_size,
        )
        cutout_volume = self._add_wedge(
            geometry_origin,
            geometry_length_y + 2 * thickness,
            mesh_size,
        )
        cut_entities, _ = gmsh.model.occ.cut(
            [(3, outer_volume)],
            [(3, cutout_volume)],
            removeObject=True,
            removeTool=True,
        )
        tip_x = geometry_origin[0] + step_1_length_x + step_2_length_x
        y_min = geometry_origin[1] - 0.5 * geometry_length_y
        y_max = geometry_origin[1] + 0.5 * geometry_length_y
        plate_x = tip_x - plate_length_x
        plate_volume = gmsh.model.occ.addBox(
            plate_x,
            y_min,
            geometry_origin[2],
            plate_length_x,
            geometry_length_y,
            plate_thickness_z,
        )
        side_plate_length_x = tip_x - geometry_origin[0]
        side_plate_volumes = [
            self._add_side_plate(
                geometry_origin[0],
                geometry_origin[0] + side_plate_length_x,
                y_min,
                side_plate_width_y,
                geometry_origin[2] + side_plate_z_min,
                geometry_origin[2] + side_plate_z_max,
                outer_origin,
                mesh_size,
            ),
            self._add_side_plate(
                geometry_origin[0],
                geometry_origin[0] + side_plate_length_x,
                y_max - side_plate_width_y,
                side_plate_width_y,
                geometry_origin[2] + side_plate_z_min,
                geometry_origin[2] + side_plate_z_max,
                outer_origin,
                mesh_size,
            ),
        ]
        side_plate_connection_volume = self._add_side_plate(
            tip_x - side_plate_connection_length_x,
            tip_x,
            y_min,
            geometry_length_y,
            geometry_origin[2] + side_plate_z_min,
            geometry_origin[2] + side_plate_z_max,
            outer_origin,
            mesh_size,
        )
        c_section_top_z = (
            geometry_origin[2] + side_plate_z_min + c_section_extension_height_z
        )
        c_section_top_z_min = c_section_top_z - c_section_top_thickness_z
        near_xz_web_volumes = [
            self._add_side_plate(
                geometry_origin[0],
                tip_x,
                y_min,
                thickness,
                geometry_origin[2] + side_plate_z_min,
                geometry_origin[2] + side_plate_z_max,
                outer_origin,
                mesh_size,
            ),
            self._add_side_plate(
                geometry_origin[0],
                tip_x,
                y_min,
                thickness,
                c_section_top_z,
                1.0,
                outer_origin,
                mesh_size,
            ),
        ]
        far_xz_web_volume = self._add_side_plate(
            geometry_origin[0],
            tip_x,
            y_max - thickness - far_xz_plate_shift_to_y0,
            thickness,
            geometry_origin[2] + side_plate_z_min,
            1.0,
            outer_origin,
            mesh_size,
        )
        c_section_extension_volume = self._add_side_plate(
            geometry_origin[0],
            tip_x,
            y_min + side_plate_width_y - c_section_extension_thickness_y,
            c_section_extension_thickness_y,
            geometry_origin[2] + side_plate_z_min,
            geometry_origin[2] + side_plate_z_min + c_section_extension_height_z,
            outer_origin,
            mesh_size,
        )
        c_section_top_volume = self._add_side_plate(
            geometry_origin[0],
            tip_x,
            y_min,
            side_plate_width_y,
            c_section_top_z_min,
            c_section_top_z,
            outer_origin,
            mesh_size,
        )
        c_section_side_extrusion_volume = gmsh.model.occ.addBox(
            geometry_origin[0] + c_section_side_extrusion_x_range[0],
            0.0,
            c_section_side_extrusion_z_range[0],
            c_section_side_extrusion_x_range[1] - c_section_side_extrusion_x_range[0],
            y_min,
            c_section_side_extrusion_z_range[1] - c_section_side_extrusion_z_range[0],
        )
        rectangular_side_extrusion_volume = gmsh.model.occ.addBox(
            geometry_origin[0]
            + rectangular_side_extrusion_center_x
            - 0.5 * rectangular_side_extrusion_size,
            0.0,
            rectangular_side_extrusion_center_z - 0.5 * rectangular_side_extrusion_size,
            rectangular_side_extrusion_size,
            y_min,
            rectangular_side_extrusion_size,
        )
        far_xz_web_y_min = y_max - thickness - far_xz_plate_shift_to_y0
        x_normal_plate_length_y = far_xz_web_y_min - y_min
        x_normal_plate_volumes = [
            self._add_x_normal_plate(
                geometry_origin[0] + x_min,
                geometry_origin[0] + x_max,
                y_min,
                x_normal_plate_length_y,
                geometry_origin,
                mesh_size,
                height_z=x_normal_plate_height_z,
            )
            for x_min, x_max in x_normal_plate_x_ranges
        ]
        x_normal_plate_to_lower_plate_y_segments = [
            (
                y_min + thickness,
                side_plate_width_y - thickness,
                c_section_top_z,
            ),
            (
                y_min + side_plate_width_y,
                far_xz_web_y_min - (y_min + side_plate_width_y),
                geometry_origin[2] + side_plate_z_max,
            ),
        ]
        x_normal_plate_to_lower_plate_volumes = [
            self._add_x_normal_plate(
                geometry_origin[0] + x_normal_plate_to_lower_plate_x_range[0],
                geometry_origin[0] + x_normal_plate_to_lower_plate_x_range[1],
                y_start,
                length_y,
                geometry_origin,
                mesh_size,
                z_min=z_min,
            )
            for y_start, length_y, z_min in x_normal_plate_to_lower_plate_y_segments
        ]
        shell_volumes = [(dim, tag) for dim, tag in cut_entities if dim == 3]
        bridge_entities, _ = gmsh.model.occ.fuse(
            shell_volumes,
            [
                (3, plate_volume),
                (3, side_plate_connection_volume),
                (3, far_xz_web_volume),
                (3, c_section_extension_volume),
                (3, c_section_top_volume),
                (3, c_section_side_extrusion_volume),
                (3, rectangular_side_extrusion_volume),
            ]
            + [(3, tag) for tag in near_xz_web_volumes]
            + [(3, tag) for tag in side_plate_volumes]
            + [(3, tag) for tag in x_normal_plate_volumes]
            + [(3, tag) for tag in x_normal_plate_to_lower_plate_volumes],
            removeObject=True,
            removeTool=True,
        )
        gmsh.model.occ.dilate(
            bridge_entities,
            0.0,
            0.0,
            0.0,
            geometry_scale,
            geometry_scale,
            geometry_scale,
        )
        gmsh.model.occ.synchronize()
        slope_corner_points = np.array(
            [
                gmsh.model.getValue(0, point_tag, [])
                for point_tag in (1, 21, 27, 37, 36, 2)
            ]
        )
        seating_corner_points = np.array(
            [gmsh.model.getValue(0, point_tag, []) for point_tag in (25, 26, 91, 90)]
        )

        volume_group = gmsh.model.addPhysicalGroup(
            3,
            [tag for dim, tag in bridge_entities if dim == 3],
        )
        gmsh.model.setPhysicalName(3, volume_group, "leguan_bridge_quarter")

        gmsh.model.mesh.generate(3)

        if visualize_mesh:
            if "-nopopup" not in sys.argv:
                gmsh.fltk.run()

        return gmsh_model, slope_corner_points, seating_corner_points


class Geom_step_to_gmsh(object):
    def __init__(self, path, curve_info=None):
        """
        Initializes a generic STEP-to-Gmsh geometry definition.

        Parameters
        ----------
        path : str
            Path to the STEP file to import.
        curve_info : dict, optional
            Mapping from curve IDs to transfinite seed counts.
        """
        self.path = path
        self.curve_info = curve_info

    def generateGmshModel(self, visualize_mesh=False):
        """
        Generates a mesh from a STEP geometry.

        Parameters
        ----------
        visualize_mesh : boolean
            A boolean value whether to open the mesh in the Gmsh GUI after generation (defaults to false).

        Returns
        -------
        gmsh_model: Object
            Gmsh model
        """
        # Initialize Gmsh
        gmsh.initialize()

        # Create Gmsh model instance
        gmsh_model = gmsh.model

        # Import the STEP file
        gmsh_model.occ.importShapes(self.path)

        # Synchronize the CAD model with Gmsh
        gmsh_model.occ.synchronize()

        if self.curve_info:
            for curve_id, seed in self.curve_info.items():
                gmsh.model.mesh.setTransfiniteCurve(int(curve_id), seed)

        # Synchronize geometry
        gmsh_model.occ.synchronize()

        # Generate mesh
        gmsh_model.mesh.generate(3)

        if visualize_mesh:
            gmsh.fltk.run()

        return gmsh_model


class APIGeometry(object):
    """Construct a Gmsh discrete model from externally supplied mesh data."""

    def __init__(self, dimension, mesh):
        """
        Initialize an API-backed geometry.

        Args:
            dimension: Topological dimension of the mesh.
            mesh: Mesh object providing coordinates, node IDs, element IDs,
                and connectivity.
        """
        self.dimension = dimension
        self.mesh_info = mesh

    def generateGmshModel(self, visualize_mesh=False):
        """
        Generates a mesh from the provided information via the API.

        Parameters
        ----------
        visualize_mesh : boolean
            a boolean value to show the mesh using Gmsh or not
        Returns
        -------
        gmsh_model: Object
            gmsh model
        """
        gmsh.initialize(sys.argv)
        gmsh_model = gmsh.model
        coords = np.asarray(self.mesh_info.coordinates)
        node_ids = np.asarray(self.mesh_info.node_ids, dtype=np.int64)
        elem_ids = np.asarray(self.mesh_info.element_ids, dtype=np.int64)
        conn = np.asarray(self.mesh_info.connectivity, dtype=np.int64)

        # Make Gmsh-compliant tags (1-based)
        node_tags = node_ids + 1  # node numbering offset from 4C
        elem_tags = elem_ids + 1  # element numbering offset from 4C
        elem_nodes = conn + 1  # node numbering offset from 4C

        # Promote from 1D or 2D coords to 3D for gmsh API
        if coords.shape[1] == 1:
            coords3 = np.column_stack(
                [coords, np.zeros(len(coords)), np.zeros(len(coords))]
            )
        elif coords.shape[1] == 2:
            coords3 = np.column_stack([coords, np.zeros(len(coords))])
        else:
            coords3 = coords

        nen = elem_nodes.shape[1]

        def etype_from(d, n):
            """
            Determine the Gmsh element family and order.

            Args:
                d: Topological dimension of the element.
                n: Number of nodes per element.

            Returns:
                A tuple containing the Gmsh element-family name and polynomial order.

            Raises:
                ValueError: If the dimension and node count are unsupported.
            """
            if d == 1 and n in (2, 3):
                return ("line", 1 if n == 2 else 2)
            elif d == 2 and n == 3:
                return ("triangle", 1)
            elif d == 2 and n == 6:
                return ("triangle", 2)
            elif d == 2 and n == 4:
                return ("quadrangle", 1)
            elif d == 2 and n in (8, 9):
                return ("quadrangle", 2)
            elif d == 3 and n == 4:
                return ("tetrahedron", 1)
            elif d == 3 and n == 10:
                return ("tetrahedron", 2)
            elif d == 3 and n == 8:
                return ("hexahedron", 1)
            elif d == 3 and n in (20, 27):
                return ("hexahedron", 2)
            else:
                raise ValueError(
                    f"Unsupported element type (dim, nodes per element) = ({d},{n})"
                )

        et_name, et_order = etype_from(self.dimension, nen)
        etype = gmsh_model.mesh.getElementType(et_name, et_order)

        try:
            tag = gmsh_model.addDiscreteEntity(self.dimension)
        except TypeError:
            gmsh_model.addDiscreteEntity(self.dimension, -1)
            tag = gmsh_model.getEntities(self.dimension)[-1][1]

        gmsh_model.mesh.addNodes(
            self.dimension,
            tag,
            node_tags.tolist(),
            coords3.reshape(-1).astype(float).tolist(),
        )
        gmsh_model.mesh.addElements(
            self.dimension,
            tag,
            [etype],
            [elem_tags.tolist()],
            [elem_nodes.reshape(-1).tolist()],
        )

        gmsh_model.mesh.renumberNodes()

        if visualize_mesh:
            if "-nopopup" not in sys.argv:
                gmsh.fltk.run()

        return gmsh_model


class _GmshMeshWithCompactVolumeNodes:
    """Proxy a Gmsh mesh while exposing compact volume-node tags."""

    def __init__(self, gmsh_mesh):
        """Initialize the proxy for a Gmsh mesh object."""
        self._gmsh_mesh = gmsh_mesh
        self._volume_node_maps = {}

    def __getattr__(self, name):
        """Delegate attributes not implemented by the proxy to the wrapped mesh."""
        return getattr(self._gmsh_mesh, name)

    def getNodes(
        self, dim=-1, tag=-1, includeBoundary=False, returnParametricCoord=True
    ):
        """Return Gmsh nodes, compacting tags for an unfiltered 3D volume query."""
        node_tags, node_coords, parametric_coords = self._gmsh_mesh.getNodes(
            dim, tag, includeBoundary, returnParametricCoord
        )

        if dim != 3 or tag != -1:
            return node_tags, node_coords, parametric_coords

        map_key = (dim, tag)
        if includeBoundary or map_key not in self._volume_node_maps:
            compact_tags = np.arange(
                1, len(node_tags) + 1, dtype=np.asarray(node_tags).dtype
            )
            self._volume_node_maps[map_key] = {
                int(original): compact
                for original, compact in zip(node_tags, compact_tags)
            }
            return compact_tags, node_coords, parametric_coords

        node_map = self._volume_node_maps[map_key]
        compact_tags = np.array(
            [
                node_map[int(original)]
                for original in node_tags
                if int(original) in node_map
            ],
            dtype=np.asarray(node_tags).dtype,
        )
        return compact_tags, node_coords, parametric_coords


class _GmshModelWithDiscreteNormals:
    """Proxy a Gmsh model and supply stored normals for discrete surfaces."""

    def __init__(self, gmsh_model, normals_by_surface):
        """Initialize the proxy with a model and surface-normal lookup."""
        self._gmsh_model = gmsh_model
        self._normals_by_surface = normals_by_surface
        self.mesh = _GmshMeshWithCompactVolumeNodes(gmsh_model.mesh)
        self.geo = gmsh_model.geo
        self.occ = gmsh_model.occ

    def __getattr__(self, name):
        """Delegate attributes not implemented by the proxy to the wrapped model."""
        return getattr(self._gmsh_model, name)

    def getNormal(self, tag, parametricCoord):
        """Return native Gmsh normals or stored normals for a discrete surface."""
        try:
            normals = self._gmsh_model.getNormal(tag, parametricCoord)
        except Exception:
            normals = []
        normals = np.asarray(normals, dtype=float)
        if normals.size > 0:
            return normals

        discrete_normals = self._normals_by_surface.get(int(tag))
        if discrete_normals is None:
            return normals

        return discrete_normals.reshape(-1)


class APDLGeometry(object):
    """Build a Gmsh discrete model from an APDL reader result."""

    def __init__(self, context, scale_geometry=1.0):
        """
        Initialize a linear Ansys mesh from parsed APDL data.

        Parameters
        ----------
        context : Mapping
            APDL reader result containing nodes, node numbers, and elements.
        scale_geometry : float
            Factor applied to the parsed node coordinates.
        """
        if not isinstance(context, Mapping):
            raise TypeError("context must be an APDL reader result mapping.")

        required_fields = {"nodes", "node_numbers", "elements"}
        missing_fields = required_fields.difference(context)
        if missing_fields:
            fields = ", ".join(sorted(missing_fields))
            raise ValueError(
                f"APDL reader result is missing required fields: {fields}."
            )
        if not isinstance(context["elements"], Mapping):
            raise TypeError("context['elements'] must be a mapping.")

        required_element_fields = {"element_number", "connectivity"}
        missing_element_fields = required_element_fields.difference(context["elements"])
        if missing_element_fields:
            fields = ", ".join(sorted(missing_element_fields))
            raise ValueError(f"Element data is missing required fields: {fields}.")

        self.dimension = None
        self.scale_geometry = scale_geometry
        self.context = context

    def _coords3(self, coords):
        """Promote one- or two-dimensional coordinates to Gmsh's 3D layout."""
        if coords.shape[1] == 1:
            return np.column_stack(
                [coords, np.zeros(len(coords)), np.zeros(len(coords))]
            )
        if coords.shape[1] == 2:
            return np.column_stack([coords, np.zeros(len(coords))])
        if coords.shape[1] == 3:
            return coords

        raise ValueError("Gmsh requires 1D, 2D, or 3D node coordinates.")

    def _infer_dimension(self, coords, nodes_per_element):
        """Infer the element dimension from coordinates and connectivity width."""
        if nodes_per_element == 2:
            return 1
        if nodes_per_element == 3:
            return 2
        if nodes_per_element in (5, 6, 8):
            return 3
        if nodes_per_element == 4:
            centered = coords - np.mean(coords, axis=0)
            scale = np.max(np.ptp(coords, axis=0))
            if np.isclose(scale, 0.0):
                return 2
            if np.linalg.matrix_rank(centered, tol=scale * 1e-12) >= 3:
                return 3
            return 2

        raise ValueError(
            "Only linear elements are supported: line2, tri3, quad4, "
            f"tet4, pyramid5, prism6, and hex8. Got {nodes_per_element} nodes."
        )

    def _gmsh_element_type(self, gmsh_model, dimension, nodes_per_element):
        """Find the linear Gmsh element type matching an APDL element layout."""
        linear_element_types = (15, 1, 2, 3, 4, 5, 6, 7)
        for element_type in linear_element_types:
            _, element_dim, _, num_nodes, _, num_primary_nodes = (
                gmsh_model.mesh.getElementProperties(element_type)
            )
            if (
                element_dim == dimension
                and num_nodes == nodes_per_element
                and num_primary_nodes == nodes_per_element
            ):
                return element_type

        raise ValueError(
            "Unsupported linear element layout "
            f"(dimension={dimension}, nodes per element={nodes_per_element})."
        )

    def _surface_node_normals(self, gmsh_model, node_tags, coords):
        """Compute outward nodal normals for every discrete surface."""
        coords3 = self._coords3(coords)
        coords_by_tag = {
            int(tag): coord
            for tag, coord in zip(np.asarray(node_tags, dtype=int), coords3)
        }
        domain_centroid = coords3.mean(axis=0)
        normals_by_surface = {}

        for _, surface_tag in gmsh_model.getEntities(2):
            surface_node_tags = gmsh_model.mesh.getNodes(
                dim=2, tag=surface_tag, includeBoundary=True
            )[0]
            if len(surface_node_tags) == 0:
                continue

            node_normals = {int(tag): [] for tag in surface_node_tags}
            surface_normal_fallback = None
            element_types, _, element_node_tags = gmsh_model.mesh.getElements(
                2, surface_tag
            )

            for element_type, flat_node_tags in zip(element_types, element_node_tags):
                _, _, _, nodes_per_element, _, _ = gmsh_model.mesh.getElementProperties(
                    int(element_type)
                )
                if nodes_per_element < 3:
                    continue

                flat_node_tags = np.asarray(flat_node_tags, dtype=int)
                for face_node_tags in flat_node_tags.reshape(-1, nodes_per_element):
                    face_coords = np.array(
                        [
                            self._node_coord(gmsh_model, coords_by_tag, tag)
                            for tag in face_node_tags
                        ]
                    )
                    normal = self._face_normal(face_coords, domain_centroid)
                    if normal is None:
                        continue

                    surface_normal_fallback = normal
                    for tag in face_node_tags:
                        tag = int(tag)
                        if tag in node_normals:
                            node_normals[tag].append(normal)

            if surface_normal_fallback is None:
                surface_coords = np.array(
                    [
                        self._node_coord(gmsh_model, coords_by_tag, tag)
                        for tag in surface_node_tags
                    ]
                )
                surface_normal_fallback = self._face_normal(
                    surface_coords, domain_centroid
                )

            if surface_normal_fallback is None:
                continue

            normals_by_surface[int(surface_tag)] = np.array(
                [
                    self._normalize_vector(np.mean(node_normals[int(tag)], axis=0))
                    if node_normals[int(tag)]
                    else surface_normal_fallback
                    for tag in surface_node_tags
                ]
            )

        return normals_by_surface

    def _node_coord(self, gmsh_model, coords_by_tag, node_tag):
        """Return a node coordinate from the local lookup or Gmsh model."""
        node_tag = int(node_tag)
        if node_tag in coords_by_tag:
            return coords_by_tag[node_tag]

        return np.asarray(gmsh_model.mesh.getNode(node_tag)[0][:3], dtype=float)

    def _face_normal(self, face_coords, domain_centroid):
        """Compute an outward unit normal for one surface face."""
        if face_coords.shape[0] < 3:
            return None

        normal = np.cross(
            face_coords[1] - face_coords[0], face_coords[2] - face_coords[0]
        )
        normal = self._normalize_vector(normal)
        if np.isclose(np.linalg.norm(normal), 0.0):
            return None

        face_centroid = face_coords.mean(axis=0)
        if np.dot(normal, face_centroid - domain_centroid) < 0.0:
            normal = -normal

        return normal

    def _normalize_vector(self, vector):
        """Normalize a vector while preserving a zero-length vector."""
        norm = np.linalg.norm(vector)
        if np.isclose(norm, 0.0):
            return vector

        return vector / norm

    def generateGmshModel(self, visualize_mesh=False):
        """
        Generates a Gmsh discrete model from parsed linear mesh data.

        Parameters
        ----------
        visualize_mesh : boolean
            A boolean value to show the mesh using Gmsh or not.
        Returns
        -------
        gmsh_model: Object
            Gmsh model.
        """
        if not gmsh.isInitialized():
            gmsh.initialize(sys.argv)

        gmsh_model = gmsh.model
        gmsh_model.add("APDLGeometry")

        coords = np.asarray(self.context["nodes"], dtype=float) * self.scale_geometry
        if coords.ndim == 1:
            coords = coords.reshape(-1, 1)
        apdl_node_tags = np.asarray(self.context["node_numbers"], dtype=np.uint64)
        elem_tags = np.atleast_1d(
            np.asarray(self.context["elements"]["element_number"], dtype=np.uint64)
        )
        apdl_connectivity = np.asarray(
            self.context["elements"]["connectivity"], dtype=np.uint64
        )
        if apdl_connectivity.ndim == 1:
            apdl_connectivity = apdl_connectivity.reshape(1, -1)

        if coords.shape[0] != apdl_node_tags.shape[0]:
            raise ValueError("Node coordinate and node tag counts do not match.")
        if elem_tags.shape[0] != apdl_connectivity.shape[0]:
            raise ValueError("Element tag and connectivity counts do not match.")

        gmsh_node_tags = np.arange(1, coords.shape[0] + 1, dtype=np.uint64)
        node_tag_map = {
            int(apdl_tag): int(gmsh_tag)
            for apdl_tag, gmsh_tag in zip(apdl_node_tags, gmsh_node_tags)
        }
        gmsh_connectivity = np.array(
            [
                [node_tag_map[int(node_tag)] for node_tag in element_nodes]
                for element_nodes in apdl_connectivity
            ],
            dtype=np.uint64,
        )

        nodes_per_element = apdl_connectivity.shape[1]
        self.dimension = self._infer_dimension(coords, nodes_per_element)
        element_type = self._gmsh_element_type(
            gmsh_model, self.dimension, nodes_per_element
        )
        self.domain_tag = gmsh_model.addDiscreteEntity(self.dimension)

        gmsh_model.mesh.addNodes(
            self.dimension,
            self.domain_tag,
            gmsh_node_tags.tolist(),
            self._coords3(coords).reshape(-1).tolist(),
        )
        gmsh_model.mesh.addElements(
            self.dimension,
            self.domain_tag,
            [element_type],
            [elem_tags.tolist()],
            [gmsh_connectivity.reshape(-1).tolist()],
        )

        gmsh_model.mesh.createTopology(True, True)
        if self.dimension == 3:
            gmsh_model.mesh.classifySurfaces(np.pi / 4, True, True, np.pi)
            gmsh_model.mesh.createGeometry()
        elif self.dimension == 2:
            gmsh_model.mesh.createGeometry()

        normals_by_surface = {}
        if self.dimension == 3:
            normals_by_surface = self._surface_node_normals(
                gmsh_model, gmsh_node_tags, coords
            )

        if visualize_mesh:
            if "-nopopup" not in sys.argv:
                gmsh.fltk.run()

        if self.dimension == 3:
            return _GmshModelWithDiscreteNormals(gmsh_model, normals_by_surface)

        return gmsh_model
