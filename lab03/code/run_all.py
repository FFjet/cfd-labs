from transport import smooth, courant, viscosity, jump, composite
from stability import harmonics, stability_map, mol
from diffusion import explicit, implicit
from output import summary


if __name__ == "__main__":
    result = {"variant": 11}
    one, ten = smooth(result)
    courant()
    harmonics(ten)
    stability_map()
    mol(result)
    viscosity(result, one)
    jump(result)
    composite(result)
    explicit(result)
    implicit(result)
    summary(result)
