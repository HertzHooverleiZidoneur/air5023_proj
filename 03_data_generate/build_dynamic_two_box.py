"""Generate the movable-box demo beside the original kitchen to reuse its assets."""

from pathlib import Path
import xml.etree.ElementTree as ET


KITCHEN = Path(__file__).resolve().parents[1] / "scenes/kitchen/generated/kitchen.xml"


def build():
    tree = ET.parse(KITCHEN)
    world = tree.getroot().find("worldbody")
    for name, x, color in (
        ("navigation_box_orange", "3.5", "0.86 0.34 0.14 1"),
        ("navigation_box_blue", "3.8", "0.12 0.42 0.85 1"),
    ):
        body = ET.SubElement(world, "body", name=name, mocap="true", pos=f"{x} -2.38 1.081")
        ET.SubElement(body, "geom", name=name, type="box", size=".09 .075 .16",
                      rgba=color, contype="1", conaffinity="1")
    output = KITCHEN.with_name("dynamic_two_box.xml")
    tree.write(output, encoding="utf-8", xml_declaration=True)
    return output


if __name__ == "__main__":
    print(build())
