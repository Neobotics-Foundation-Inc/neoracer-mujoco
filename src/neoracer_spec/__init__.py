"""
A car's specification and what the simulators run, derived from it. Pure
Python with numpy, no MuJoCo, so any program can read the car.

    provenance.Sourced  a value with its source, its status (measured,
                        documented, assumed, estimated or chosen) and the
                        values other sources give
    spec.Spec           what the car is, part by part, every value Sourced.
                        neoracer.NEORACER is the NeoRacer.
      derive.derive     the simulators' parameters (DerivedParams): the
                        MuJoCo model's numbers (ModelParams), the LiDAR's
                        scan, the encoder's filter, full lock
    distribution        the distribution of a number: Fixed, Uniform in a
                        range or Normal, each a pure function of a unit draw
    mjcf.car_xml        ModelParams written into the car's XML
    cars.CarSpec        a car that has a spec: a Spec or a RacecarNeoV2
    parts               the parts that both cars' models have, such as the
                        LiDAR's beams, the springs and the servo, and the
                        solver's options (SOLVER)

Each step is a pure function from one type to the next. A variant of the
car is a variant of its parts: tree.at(NEORACER, lambda car: car.motor).set(...).

The package also runs on the browser's Python 3.12, which evaluates
annotations when it defines them, so a module whose types name types below
them starts with `from __future__ import annotations`.
"""
