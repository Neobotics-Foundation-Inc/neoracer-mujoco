"""
A NeoRacer's model as a folder of files that MuJoCo without Python loads,
the browser's WebAssembly build included. The settings beside the model are
derive(car) (neoracer_spec).

The XML is assets.car_xml(car), so a variant of the NeoRacer is a car of its
own:

    car = at(NEORACER, lambda c: c.battery.voltage).set(chosen(7.4, "slower"))
    write(car, "dist/slow")               # dist/slow/neoracer.mjz for the web
"""

import os

from neoracer_spec.spec import Spec

from . import assets

XML_NAME = os.path.basename(assets.DEFAULT_CAR)
MJZ_NAME = "neoracer.mjz"


def write(car: Spec, folder: str | os.PathLike[str]) -> None:
    """Write to folder the car's XML (XML_NAME), the files it names, and an
    archive of them (MJZ_NAME, assets.write_mjz) that MjSpec.from_zip and
    MuJoCo's WebAssembly build load. folder must not be assets/, whose
    template the car's XML is made from."""
    xml = assets.write_car(assets.car_xml(car), XML_NAME, folder)
    assets.write_mjz(xml, os.path.join(folder, MJZ_NAME))
