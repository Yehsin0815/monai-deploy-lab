# Lab 1 extension: a new Operator that receives an in-memory image (numpy ndarray)
# and performs intensity clipping + rescaling before the Gaussian smoothing step.
import numpy as np

from monai.deploy.core import Fragment, Operator, OperatorSpec


class IntensityClipOperator(Operator):
    """Clips image intensities to the [low, high] percentile range and rescales them to [0, 1].

    Input port  "in1":  numpy.ndarray (H, W, C), float
    Output port "out1": numpy.ndarray (H, W, C), float in [0, 1]
    """

    def __init__(self, fragment: Fragment, *args, low_percentile: float = 2.0, high_percentile: float = 98.0, **kwargs):
        self.low_percentile = low_percentile
        self.high_percentile = high_percentile
        self.index = 0
        # Need to call the base class constructor last
        super().__init__(fragment, *args, **kwargs)

    def setup(self, spec: OperatorSpec):
        spec.input("in1")
        spec.output("out1")

    def compute(self, op_input, op_output, context):
        self.index += 1
        print(f"Number of times operator {self.name} whose class is defined in {__name__} called: {self.index}")
        data_in = np.asarray(op_input.receive("in1"), dtype=np.float64)
        low, high = np.percentile(data_in, [self.low_percentile, self.high_percentile])
        clipped = np.clip(data_in, low, high)
        data_out = (clipped - low) / (high - low) if high > low else np.zeros_like(clipped)
        print(
            f"[{self.name}] clip range = ({low:.4f}, {high:.4f}), "
            f"input max = {data_in.max():.4f}, output max = {data_out.max():.4f}"
        )
        op_output.emit(data_out, "out1")
