from dynamics import convergence, stability, oscillator, pendulum
from spatial import derivative, quadrature, manufactured
from output import summary


if __name__ == "__main__":
    result = {"variant": 11}
    derivative(result)
    quadrature(result)
    manufactured(result)
    convergence(result)
    stability(result)
    oscillator(result)
    pendulum(result)
    summary(result)
