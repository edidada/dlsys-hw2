from typing import Optional, Any, Union
from ..autograd import NDArray
from ..autograd import Op, Tensor, Value, TensorOp
from ..autograd import TensorTuple, TensorTupleOp

from .ops_mathematic import *

import numpy as array_api

class LogSoftmax(TensorOp):
    def compute(self, Z: NDArray) -> NDArray:
        ### BEGIN YOUR SOLUTION
        shifted = Z - array_api.max(Z, axis=1, keepdims=True)
        return shifted - array_api.log(array_api.sum(array_api.exp(shifted), axis=1, keepdims=True))
        ### END YOUR SOLUTION

    def gradient(self, out_grad: Tensor, node: Tensor):
        ### BEGIN YOUR SOLUTION
        totals = summation(out_grad, axes=(1,))
        totals = broadcast_to(reshape(totals, (out_grad.shape[0], 1)), out_grad.shape)
        return out_grad - exp(node) * totals
        ### END YOUR SOLUTION


def logsoftmax(a: Tensor) -> Tensor:
    return LogSoftmax()(a)


class LogSumExp(TensorOp):
    def __init__(self, axes: Optional[tuple] = None) -> None:
        self.axes = axes

    def compute(self, Z: NDArray) -> NDArray:
        ### BEGIN YOUR SOLUTION
        maximum = array_api.max(Z, axis=self.axes, keepdims=True)
        result = array_api.log(array_api.sum(array_api.exp(Z - maximum), axis=self.axes))
        return result + array_api.reshape(maximum, result.shape)
        ### END YOUR SOLUTION

    def gradient(self, out_grad: Tensor, node: Tensor):
        ### BEGIN YOUR SOLUTION
        Z = node.inputs[0]
        axes = self.axes
        if axes is None:
            axes = tuple(range(len(Z.shape)))
        elif isinstance(axes, int):
            axes = (axes,)
        axes = tuple(axis % len(Z.shape) for axis in axes)
        shape = tuple(1 if i in axes else size for i, size in enumerate(Z.shape))
        output = broadcast_to(reshape(node, shape), Z.shape)
        adjoint = broadcast_to(reshape(out_grad, shape), Z.shape)
        return adjoint * exp(Z - output)
        ### END YOUR SOLUTION


def logsumexp(a: Tensor, axes: Optional[tuple] = None) -> Tensor:
    return LogSumExp(axes=axes)(a)
