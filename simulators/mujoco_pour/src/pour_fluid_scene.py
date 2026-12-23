"""MuJoCo scene builder for Simulated Fluid Pouring (Franka Panda + ManiSkill2 Pour-v0 props)."""

from pathlib import Path
import xml.etree.ElementTree as ET
import numpy as np

from particle_fluid import BOTTLE_INNER, BOTTLE_OUTER, radius_at

ROOT = Path(__file__).resolve().parents[1]


def add(parent, tag, **attrs):
    return ET.SubElement(parent, tag, {k: str(v) for k, v in attrs.items()})


def vector(x):
    return " ".join(str(float(v)) for v in x)


def look_axes(position, target):
    z = np.asarray(position) - np.asarray(target)
    z = z / np.linalg.norm(z)
    x = np.cross([0.0, 0.0, 1.0], z)
    x = x / np.linalg.norm(x)
    y = np.cross(z, x)
    return vector(np.r_[x, y])


def cosmetic(parent, **attrs):
    return add(parent, "geom", contype=0, conaffinity=0, mass=0, **attrs)


def _setup_bench(root, size=384, camera=None):
    world = root.find("worldbody")
    asset = root.find("asset")
    for light in list(world.findall("light")):
        world.remove(light)
    visual = add(root, "visual")
    add(visual, "global", offwidth=size, offheight=size)
    add(visual, "quality", shadowsize=4096, offsamples=4)
    add(visual, "map", znear=0.01, shadowclip=2, shadowscale=1)
    add(visual, "headlight", ambient=".30 .30 .30", diffuse=".13 .13 .13", specular=".05 .05 .05")
    add(asset, "texture", name="studio_sky", type="skybox", builtin="gradient", rgb1=".81 .87 .93", rgb2=".96 .97 .98", width=256, height=1536)
    for name, color, spec in [
        ("bench_top", ".72 .74 .73 1", 0.12),
        ("aluminum", ".50 .57 .64 1", 0.45),
        ("powder_blue", ".15 .31 .46 1", 0.2),
        ("graphite", ".12 .15 .18 1", 0.1),
        ("floor", ".48 .54 .59 1", 0.08),
        ("wall", ".75 .79 .82 1", 0.1),
        ("mat", ".42 .54 .57 1", 0.1),
        ("orange", ".95 .39 .08 1", 0.2),
        ("label_white", ".97 .97 .94 1", 0.1),
        ("station_green", ".12 .55 .31 1", 0.12),
    ]:
        add(asset, "material", name=name, rgba=color, specular=spec, shininess=0.25)

    add(world, "geom", name="table", type="box", pos=".35 0 .1825", size=".70 .51 .0175", material="bench_top", friction=".6 .005 .0001")
    for y in [-0.47, 0.47]:
        cosmetic(world, type="box", pos=f".35 {y} .125", size=".64 .022 .04", material="powder_blue")
    for x in [-0.25, 0.95]:
        cosmetic(world, type="box", pos=f"{x} 0 .125", size=".022 .46 .04", material="powder_blue")
        for y in [-0.45, 0.45]:
            cosmetic(world, type="box", pos=f"{x} {y} -.19", size=".025 .025 .315", material="aluminum")
            cosmetic(world, type="box", pos=f"{x} {y} -.515", size=".035 .035 .02", material="graphite")
            cosmetic(world, type="box", pos=f"{x + .026} {y} -.19", size=".001 .006 .29", material="graphite")
    add(world, "geom", name="floor", type="plane", pos="0 0 -.55", size="5 5 .1", material="floor")
    cosmetic(world, type="box", pos="-1.25 0 .9", size=".025 2 1.45", material="wall")
    cosmetic(world, type="box", pos="0 -1.75 .9", size="2 .025 1.45", material="wall")
    for z in [-0.35, 0.2, 0.75, 1.3]:
        cosmetic(world, type="box", pos="-1.22 0 " + str(z), size=".001 2 .003", material="aluminum")
    cosmetic(world, type="box", pos="-.85 -.9 -.13", size=".23 .31 .40", material="powder_blue")
    for z in [-0.40, -0.19, 0.02, 0.22]:
        cosmetic(world, type="box", pos=f"-.615 -.9 {z}", size=".003 .285 .085", material="bench_top")
        cosmetic(world, type="capsule", fromto=f"-.60 -1.0 {z} -.60 -.80 {z}", size=".005", material="graphite")
    for x in [-0.25, 0.95]:
        for y in [-0.45, 0.45]:
            cosmetic(world, type="cylinder", pos=f"{x} {y} .201", size=".006 .001", material="aluminum")
    for name, pos, target, fovy in [("external", [1.02, 0.78, 1.15], [0.49, -0.02, 0.24], 43), ("overview", [1.42, -1.42, 1.19], [0.28, -0.02, 0.29], 53)]:
        if name == "external" and camera:
            pos, target, fovy = camera["position"], camera["lookat"], camera["fovy"]
        add(world, "camera", name=name, pos=vector(pos), xyaxes=look_axes(pos, target), fovy=fovy)


def _setup_lighting(root):
    world = root.find("worldbody")
    for light in list(world.findall("light")):
        world.remove(light)
    visual = root.find("visual")
    if visual is None:
        visual = add(root, "visual")
    head = visual.find("headlight")
    if head is None:
        head = add(visual, "headlight")
    head.attrib.update(ambient=".38 .38 .38", diffuse=".10 .10 .10", specular=".03 .03 .03")
    quality = visual.find("quality")
    if quality is None:
        quality = add(visual, "quality")
    quality.attrib.update(shadowsize="4096", offsamples="4")
    mapping = visual.find("map")
    if mapping is None:
        mapping = add(visual, "map")
    mapping.attrib.update(shadowclip="2", shadowscale="1")
    for name, pos, direction, diffuse, shadow in [
        ("key", ".3 -.3 2.8", "0 .1 -1", ".40 .39 .37", "true"),
        ("fill", "1.4 .8 1.5", "-.6 -.3 -1", ".24 .26 .29", "false"),
        ("wall_fill", "1.4 1.1 1.3", "-1 -.5 -.1", ".32 .32 .31", "false"),
        ("rim", "-.7 -.8 1.8", ".4 .4 -1", ".12 .13 .15", "false"),
    ]:
        add(world, "light", name=name, pos=pos, dir=direction, directional="true", diffuse=diffuse, specular=".08 .08 .08", castshadow=shadow)


def hollow_walls(asset, body, name, inner, outer, mass=0.033):
    segments = 24
    for k in range(len(inner) - 1):
        z0, z1 = inner[k, 1], inner[k + 1, 1]
        ri0, ri1 = inner[k, 0], inner[k + 1, 0]
        ro0, ro1 = radius_at(z0, outer), radius_at(z1, outer)
        for i in range(segments):
            angles = np.array([i, i + 1]) * 2 * np.pi / segments
            vertices = []
            for z, ri, ro in [(z0, ri0, ro0), (z1, ri1, ro1)]:
                for r in [ri, ro]:
                    for a in angles:
                        vertices.extend([r * np.cos(a), r * np.sin(a), z])
            mesh = f"{name}_wall_{k}_{i}"
            add(asset, "mesh", name=mesh, vertex=vector(vertices))
            add(
                body,
                "geom",
                name=mesh,
                type="mesh",
                mesh=mesh,
                rgba="0 0 0 0",
                mass=mass / (segments * (len(inner) - 1)),
                friction="1.3 .02 .002",
                condim="6",
                priority="1",
                solref=".004 1",
                solimp=".999 .999 .001",
            )


def fluid_scene(cfg, params):
    root = ET.parse(ROOT / "assets/franka_emika_panda/panda.xml").getroot()
    root.set("model", "weavepace_pour_fluid")
    root.find("compiler").set("meshdir", str(ROOT / "assets/franka_emika_panda/assets"))
    root.remove(root.find("keyframe"))
    root.find("option").attrib.update(timestep=str(cfg["physics_dt"]), iterations="100", cone="elliptic")
    world = root.find("worldbody")
    world.find("body[@name='link0']").set("pos", "0 0 .20")
    add(root.find(".//body[@name='hand']"), "site", name="tcp", pos="0 0 .1034", size=".002", rgba="0 0 0 0")
    root.find(".//general[@name='actuator8']").attrib.update(ctrlrange="0 .08", gainprm="1200 0 0", biasprm="0 -2400 -35", forcerange="-30 30")
    for finger in ["left_finger", "right_finger"]:
        for g in root.find(f".//body[@name='{finger}']").findall("geom"):
            if "collision" in g.get("class", ""):
                g.attrib.update(condim="6", friction="1.5 .025 .002", solimp=".99 .99 .001", solref=".010 1", priority="1")
    _setup_bench(root, cfg["image_size"], camera=cfg["camera"])
    _setup_lighting(root)

    # Fixed cameras use world coordinates; wrist camera uses the hand frame.
    for name, camera in cfg.get("additional_cameras", {}).items():
        if name in ["external", "overview"]:
            raise ValueError("Duplicate camera name")
        parent = world if camera["parent"] == "world" else root.find(f".//body[@name='{camera['parent']}']")
        if parent is None:
            raise ValueError(f"Unknown camera parent: {camera['parent']}")
        pos = np.asarray(camera["position"], float)
        target = np.asarray(camera["lookat"], float)
        up = np.asarray(camera.get("up", [0, 0, 1]), float)
        z = pos - target
        z /= np.linalg.norm(z)
        x = np.cross(up, z)
        if np.linalg.norm(x) < 1e-8:
            raise ValueError("Camera up is parallel to view direction")
        x /= np.linalg.norm(x)
        y = np.cross(z, x)
        add(parent, "camera", name=name, mode="fixed", pos=vector(pos), xyaxes=vector(np.r_[x, y]), fovy=camera["fovy"])

    root.find("visual/headlight").attrib.update(ambient=".25 .25 .25", diffuse=".06 .06 .06")
    for name, value in [("key", ".40 .39 .37"), ("fill", ".16 .18 .21"), ("wall_fill", ".12 .12 .11"), ("rim", ".10 .11 .13")]:
        world.find(f"light[@name='{name}']").set("diffuse", value)
    for g in world.findall("geom"):
        if g.get("material") == "graphite" and g.get("size") == ".035 .035 .02":
            pos = np.fromstring(g.get("pos"), sep=" ")
            pos[2] = -0.53
            g.set("pos", vector(pos))

    visual = cfg.get("appearance", {})
    if visual:
        root.find("visual/quality").set("offsamples", str(visual.get("samples", 4)))
        root.find("visual/map").set("shadowclip", "1")
        root.find("visual/headlight").attrib.update(ambient=".32 .32 .32", diffuse=".12 .12 .12")

    asset = root.find("asset")
    add(asset, "material", name="ms2_glass", rgba=visual.get("glass_rgba", ".80 .86 .87 .22"), specular=".45" if visual else ".65", shininess=".65" if visual else ".8")
    add(asset, "material", name="liquid_blue", rgba=visual.get("water_rgba", ".015 .40 .66 1"), specular=".55" if visual else ".75", shininess=".55" if visual else ".75")
    for name, scale in [("bottle", 0.025), ("beaker", 0.04)]:
        add(asset, "mesh", name="ms2_" + name, file=str(ROOT / "assets/maniskill2_pour" / f"{name}.obj"), scale=f"{scale} {scale} {scale}")

    c = cfg["pour"]
    home = np.array(params.get("home", c["home"]))
    cup = np.array(params["cup"])
    add(world, "geom", name="home_pad", type="box", pos=vector([*home[:2], 0.202]), size=".06 .06 .002", material="mat")
    add(world, "geom", name="cup_pad", type="box", pos=vector([*cup[:2], 0.202]), size=".07 .065 .002", material="mat")

    bottle = add(world, "body", name="pitcher", pos=vector(home))
    add(bottle, "freejoint", name="pitcher_joint")
    # Inertia integrated over the original GLB solid, at the stated glass density.
    scale = c["glass_density"] / 2500.0
    add(bottle, "inertial", pos="0 0 .065620284582", mass=0.274607167294 * scale, diaginertia=vector(np.array([0.00058922023488, 0.000589220231956, 0.00017204479198]) * scale))
    cosmetic(bottle, type="mesh", mesh="ms2_bottle", material="ms2_glass")
    hollow_walls(asset, bottle, "bottle", BOTTLE_INNER, BOTTLE_OUTER)
    add(bottle, "geom", name="bottle_bottom", type="cylinder", pos="0 0 -.001714", size=".0286 .001714", mass=".006", rgba="0 0 0 0", priority="1", condim="6", friction=".8 .02 .006", solref=".010 1", solimp=".99 .99 .001")
    add(bottle, "site", name="grip", pos=f'0 0 {c["grip_z"]}', size=".001", rgba="0 0 0 0")
    add(bottle, "site", name="spout", pos=f'0 0 {c["lip_z"]}', size=".001", rgba="0 0 0 0")

    receiver = add(world, "body", name="receiver", pos=vector(cup))
    cosmetic(receiver, type="mesh", mesh="ms2_beaker", material="ms2_glass")
    hollow_walls(asset, receiver, "beaker", np.array([[0.034454, 0.004164], [0.035029, 0.079567]]), np.array([[0.04, 0.004164], [0.04, 0.079567]]), 0.03)
    add(receiver, "geom", name="beaker_bottom", type="cylinder", pos="0 0 .002082", size=".04 .002082", rgba="0 0 0 0")

    # Target volume red band matching upstream Pour-v0.
    level = 0.004164 + c["target_ml"] * 1e-6 / (np.pi * 0.0347**2)
    for i in range(64):
        angle = (i + 0.5) * 2 * np.pi / 64
        cosmetic(receiver, type="box", pos=vector([0.0405 * np.cos(angle), 0.0405 * np.sin(angle), level]), size=".0006 .002 .002", euler=f"0 0 {angle}", rgba=".85 .035 .025 .85")

    # Fixed mesh buffer for particle-derived marching-cubes fluid surface.
    nv = cfg["fluid"]["max_vertices"]
    nf = cfg["fluid"]["max_faces"]
    i = np.arange(nv)
    z = 1 - 2 * (i + 0.5) / nv
    a = i * 2.399963229728653
    rad = np.sqrt(1 - z * z)
    vertices = np.stack([rad * np.cos(a), rad * np.sin(a), z], axis=1)
    f = np.arange(nf)
    faces = np.stack([f % nv, (f + 1) % nv, (f + 2) % nv], axis=1)
    add(asset, "mesh", name="fluid_surface", vertex=vector(vertices.reshape(-1)), normal=vector(vertices.reshape(-1)), face=" ".join(map(str, faces.reshape(-1))), smoothnormal="true")
    cosmetic(world, name="fluid_surface_geom", type="mesh", mesh="fluid_surface", material="liquid_blue")

    if visual.get("cup_readability", False):
        from pour_cup_readability import apply_cup_readability
        apply_cup_readability(root, cfg)
    return ET.tostring(root, encoding="unicode")
