import torch

from options import P_MAX, P_MIN
from spflow.interfaces.classifier import Classifier
from spflow.meta import Scope
from spflow.modules.leaves import Bernoulli
from spflow.modules.products import Product
from spflow.modules.sums import Sum


def create_custom_classif_pc(scope_len: int, channels=1, ):
    scope = Scope(range(scope_len))

    out_channels = channels

    inpts1 = []
    for i in range(scope_len):
        inpts1.append(Bernoulli(scope=i, out_channels=out_channels))

    inpts2 = []
    for i in range(scope_len):
        inpts2.append(Bernoulli(scope=i, out_channels=out_channels))

    prod1 = Product(inputs=[inpts1[0], inpts1[1]])
    prod2 = Product(inputs=[inpts1[0], inpts1[1]])
    prod3 = Product(inputs=[inpts1[2], inpts2[3]])
    prod4 = Product(inputs=[inpts2[2], inpts2[3]])

    sum1 = Sum(inputs=[prod1, prod2], out_channels=out_channels)
    sum2 = Sum(inputs=[prod1, prod2], out_channels=out_channels)
    sum3 = Sum(inputs=[prod3, prod4], out_channels=out_channels)
    sum4 = Sum(inputs=[prod3, prod4], out_channels=out_channels)

    prod5 = Product(inputs=[sum1, sum3])
    prod6 = Product(inputs=[sum1, sum4])
    prod7 = Product(inputs=[sum2, sum3])
    prod8 = Product(inputs=[sum2, sum4])

    sum5 = Sum(inputs=[prod5, prod8], out_channels=out_channels)
    sum6 = Sum(inputs=[prod6, prod7], out_channels=out_channels)

    prod9 = Product(inputs=[sum5, inpts1[4]])
    prod10 = Product(inputs=[sum6, inpts2[4]])

    next_prod_1 = prod9
    next_prod_2 = prod10
    for i in range(5, 10):
        next_sum_1 = Sum(inputs=[next_prod_1, next_prod_2], out_channels=out_channels)
        next_sum_2 = Sum(inputs=[next_prod_1, next_prod_2], out_channels=out_channels)
        next_prod_1 = Product(inputs=[next_sum_1, inpts1[i]])
        next_prod_2 = Product(inputs=[next_sum_2, inpts2[i]])

    class SUM_CLASSIFY(Sum, Classifier):
        def __init__(self, inputs, out_channels):
            super(SUM_CLASSIFY, self).__init__(inputs, out_channels)

        def predict_proba(self, data: torch.Tensor):
            log_post = self.log_likelihood(data).reshape(-1, 2)
            log_post = torch.softmax(log_post, dim=1)
            return log_post

    rat = SUM_CLASSIFY(inputs=[next_prod_1, next_prod_2], out_channels=2)
    return rat


def get_accuracy(module, test_data: torch.Tensor):
    preds = module.predict(torch.Tensor(test_data[:, :-1]))
    return (preds == test_data[:, -1]).sum() / len(preds)


def get_logic(node, min_prob=0.9, channel=0):
    if isinstance(node, Sum):
        weights = node.weights[:, :, channel, :]
        cat = next(node.children())
        module_list = next(cat.children())
        channels = cat.in_shape.channels
        inputs = len(module_list)
        sorted_weights_idx = torch.argsort(weights.flatten(), descending=True)
        children = []
        for child in module_list:
            children.append(child)

        res = []
        cprob = 0.0
        for weight_idx in sorted_weights_idx:
            cprob += weights.flatten()[weight_idx]

            selected_child = (weight_idx // channels).item()
            selected_channel = (weight_idx % channels).item()
            res.append(
                "(" + " | ".join(get_logic(module_list[selected_child], min_prob, channel=selected_channel)) + ")")
            if cprob > min_prob:
                break

        return ["(" + " | ".join(res) + ")"]

    elif isinstance(node, Product):
        res = []

        cat = next(node.children())
        module_list = next(cat.children())
        channels = cat.in_shape.channels

        for child in module_list:
            res.append("(" + " & ".join(get_logic(child, min_prob, channel)) + ")")

        return [" & ".join(res)]

    elif isinstance(node, Bernoulli):
        probs = node.probs.flatten()[channel]
        scope = str(node.scope)

        if probs > 0.9:
            res = f"x{scope}"
        elif P_MAX > probs > P_MIN:
            res = f"(x{scope} | ~x{scope})"
        else:
            res = f"~x{scope}"

        return [res]
        # return [f"x{scope}" if probs > 0.5 else f"~x{scope}"]
