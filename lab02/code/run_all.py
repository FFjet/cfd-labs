import os

# В серии малых СЛАУ накладные расходы многопоточности велики.
os.environ["OPENBLAS_NUM_THREADS"] = "1"

from shooting import blasius, falkner_skan, BETA
from layer import grid_study, spectrum, evolution
from relaxation import reactor
from output import summary


if __name__ == "__main__":
    result = {"variant": 11}
    s_bl = blasius(result)
    falkner_skan(result, s_bl)
    grid_study(result, s_bl, BETA)
    spectrum(result)
    evolution(result)
    reactor(result)
    summary(result)
