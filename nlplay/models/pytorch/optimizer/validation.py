"""Constructor checks shared by the Adam like optimizers, so that invalid values fail before the first step."""


def check_adam_hyperparameters(lr: float, betas: tuple[float, float], eps: float, weight_decay: float,
                               positive_lr: bool = False) -> None:
    """
    :param positive_lr: reject lr = 0, for optimizers dividing by the initial learning rate (e.g. AdaBound).
    """
    if not (lr > 0.0 if positive_lr else lr >= 0.0):
        raise ValueError(f"Invalid learning rate: {lr}")
    if not eps > 0.0:
        raise ValueError(f"Invalid epsilon value: {eps}")
    if len(betas) != 2:
        raise ValueError(f"betas must contain exactly two values: {betas}")
    for index, beta in enumerate(betas):
        if not 0.0 <= beta < 1.0:
            raise ValueError(f"Invalid beta parameter at index {index}: {beta}")
    if not weight_decay >= 0.0:
        raise ValueError(f"Invalid weight_decay value: {weight_decay}")
