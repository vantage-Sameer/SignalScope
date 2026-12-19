
from core.signals import Signal
from core.convolution import convolve_signals


class LTISystem:
    """
    Representation of a Linear Time-Invariant system
    through its impulse response.
    """

    def __init__(self, impulse_response: Signal):
        if not isinstance(impulse_response, Signal):
            raise TypeError("Impulse response must be a Signal object.")

        self.impulse_response = impulse_response

    def apply(self, input_signal: Signal) -> Signal:
        """
        Apply the LTI system to an input signal.

        Output:
            y = x * h
        """

        if not isinstance(input_signal, Signal):
            raise TypeError("Input must be a Signal object.")

        if input_signal.domain != self.impulse_response.domain:
            raise ValueError(
                "Input and impulse response must have the same domain."
            )

        return convolve_signals(
            input_signal,
            self.impulse_response
        )
