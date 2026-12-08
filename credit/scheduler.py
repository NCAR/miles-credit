import copy
import math
import torch
from torch.optim.lr_scheduler import LRScheduler
from torch.optim.lr_scheduler import LambdaLR, ReduceLROnPlateau, CosineAnnealingLR
from credit.models.checkpoint import FSDPOptimizerWrapper

update_on_batch = ["cosine-annealing-restarts", "linear-warmup-cosine", "warmup-stable-decay"]
update_on_epoch = ["lambda", "plateau", "cosine-annealing"]


class LinearWarmupCosineScheduler(LRScheduler):
    """Linear warmup followed by cosine decay to min_lr.

    Steps are batch-level (call scheduler.step() after each optimizer.step()).

    Args:
        optimizer: Wrapped optimizer.
        warmup_steps: Number of steps to linearly ramp lr from 0 to base_lr.
        total_steps: Total number of steps (warmup + cosine decay).
        min_lr: Minimum learning rate at the end of decay (absolute value).
        last_epoch: Used by LRScheduler for resume; -1 means start from scratch.
    """

    def __init__(
        self,
        optimizer,
        warmup_steps: int = 1000,
        total_steps: int = 500_000,
        min_lr: float = 1e-5,
        last_epoch: int = -1,
    ):
        self.warmup_steps = warmup_steps
        self.total_steps = total_steps
        self.min_lr = min_lr
        super().__init__(optimizer, last_epoch=last_epoch)

    def get_lr(self):
        step = self.last_epoch
        lrs = []
        for base_lr in self.base_lrs:
            if step < self.warmup_steps:
                lr = base_lr * step / max(1, self.warmup_steps)
            else:
                progress = (step - self.warmup_steps) / max(1, self.total_steps - self.warmup_steps)
                progress = min(progress, 1.0)
                cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
                lr = self.min_lr + (base_lr - self.min_lr) * cosine
            lrs.append(lr)
        return lrs


WSD_DECAYS = ("1-sqrt", "linear")


def wsd_factor(step: int, warmup_steps: int, decay_start: int, total_steps: int, decay: str = "1-sqrt") -> float:
    """Fraction ``u`` of the peak-to-min_lr span at ``step``: ``lr = min_lr + (peak − min_lr) u`` after warmup.

    During warmup the LR is ``peak · step / warmup_steps``; see :meth:`WarmupStableDecayScheduler.get_lr`.
    """
    if step < decay_start:
        return 1.0
    span = total_steps - decay_start
    t = min(step - decay_start, span) / span
    return 1.0 - (math.sqrt(t) if decay == "1-sqrt" else t)


class WarmupStableDecayScheduler(LRScheduler):
    """Warmup-stable-decay (WSD): linear warmup, constant, then 1-sqrt (or linear) decay to ``min_lr``.

    Linear warmup from 0 to the base LR over ``warmup_steps``, constant until ``decay_start``, then decay to
    ``min_lr`` at ``total_steps`` and constant after that. ``decay="1-sqrt"`` (default) is
    ``lr = min_lr + (base_lr - min_lr) * (1 - sqrt(t / T))`` with ``t`` steps since ``decay_start`` and
    ``T = total_steps - decay_start`` (Hägele et al. 2024, arXiv:2405.18392); ``"linear"`` is the straight line.

    Steps are batch-level, like ``LinearWarmupCosineScheduler``: the gen2 trainer steps it once per micro-batch,
    so with gradient accumulation give the step counts in micro-batches (optimizer steps x grad_accum_every).

    Resume through ``scheduler_state_dict`` restores the progress (``last_epoch``) but keeps the schedule
    arguments of the current config (see :meth:`load_state_dict`), so a run saved during the constant phase can
    be extended or given a different decay by editing ``decay_start``, ``total_steps``, ``min_lr`` or ``decay``.

    Args:
        optimizer: Wrapped optimizer.
        warmup_steps: Steps to ramp the LR linearly from 0 to base_lr.
        decay_start: Step at which the decay begins (end of the constant phase).
        total_steps: Step at which the LR reaches min_lr.
        min_lr: Final learning rate (absolute value).
        decay: "1-sqrt" or "linear".
        last_epoch: Used by LRScheduler for resume; -1 means start from scratch.
    """

    def __init__(
        self,
        optimizer,
        warmup_steps: int,
        decay_start: int,
        total_steps: int,
        min_lr: float = 1e-5,
        decay: str = "1-sqrt",
        last_epoch: int = -1,
    ):
        if not 0 <= warmup_steps <= decay_start < total_steps:
            raise ValueError(f"wsd: need 0 <= warmup_steps <= decay_start < total_steps, got "
                             f"{warmup_steps}, {decay_start}, {total_steps}")  # fmt: skip
        if decay not in WSD_DECAYS:
            raise ValueError(f"wsd: decay must be one of {WSD_DECAYS}, got {decay!r}")
        self.warmup_steps = int(warmup_steps)
        self.decay_start = int(decay_start)
        self.total_steps = int(total_steps)
        self.min_lr = float(min_lr)
        self.decay = decay
        super().__init__(optimizer, last_epoch=last_epoch)

    def get_lr(self):
        step = self.last_epoch
        if step < self.warmup_steps:
            return [base * step / self.warmup_steps for base in self.base_lrs]
        u = wsd_factor(step, self.warmup_steps, self.decay_start, self.total_steps, self.decay)
        return [self.min_lr + (base - self.min_lr) * u for base in self.base_lrs]

    # Schedule arguments; on resume they come from the config, not the checkpoint.
    _CONFIG_FIELDS = ("warmup_steps", "decay_start", "total_steps", "min_lr", "decay")

    def load_state_dict(self, state_dict: dict) -> None:
        """Restore the progress from ``state_dict`` and keep this instance's schedule arguments.

        ``LRScheduler.load_state_dict`` would overwrite the schedule arguments with the checkpoint's, silently
        ignoring a changed config. The optimizer's LR is then set for the restored step, so the first step after
        resume already follows the current schedule.
        """
        super().load_state_dict({k: v for k, v in state_dict.items() if k not in self._CONFIG_FIELDS})
        lrs = self.get_lr()
        for group, lr in zip(self.optimizer.param_groups, lrs):
            group["lr"] = lr
        self._last_lr = list(lrs)


def load_scheduler(optimizer, conf):
    """
    Load a learning rate scheduler based on the configuration.

    Parameters:
    - optimizer: The PyTorch optimizer.
    - conf: The configuration dictionary.

    Returns:
    - scheduler: The PyTorch learning rate scheduler.
    """
    conf = copy.deepcopy(conf)

    if isinstance(optimizer, FSDPOptimizerWrapper):
        optimizer = optimizer.optim

    if conf["trainer"]["use_scheduler"]:
        scheduler_type = conf["trainer"]["scheduler"]["scheduler_type"]
        del conf["trainer"]["scheduler"]["scheduler_type"]
        if scheduler_type == "lambda":
            scheduler = LambdaLR(optimizer, lr_lambda=lr_lambda_phase1)
        elif scheduler_type == "plateau":
            scheduler = ReduceLROnPlateau(optimizer, **conf["trainer"]["scheduler"])
        elif scheduler_type == "cosine-annealing":
            scheduler = CosineAnnealingLR(optimizer, **conf["trainer"]["scheduler"])
        elif scheduler_type == "cosine-annealing-restarts":
            scheduler = CosineAnnealingWarmupRestarts(optimizer, **conf["trainer"]["scheduler"])
        elif scheduler_type == "linear-warmup-cosine":
            scheduler = LinearWarmupCosineScheduler(optimizer, **conf["trainer"]["scheduler"])
        elif scheduler_type == "warmup-stable-decay":
            scheduler = WarmupStableDecayScheduler(optimizer, **conf["trainer"]["scheduler"])
        else:
            raise ValueError(f"Invalid scheduler_type: {scheduler_type}")
    else:
        scheduler = None

    return scheduler


# Define a half-cosine decay learning rate schedule for the second phase
def lr_lambda_phase2(step, total_updates_phase2=299000):
    step_tensor = torch.tensor(step, dtype=torch.float32)
    return 0.5 * (1 + torch.cos((step_tensor / total_updates_phase2) * 3.1415))


# Combine the learning rate schedules
def phased_lr_lambda(step, total_updates_phase1=1000, total_updates_phase2=299000):
    if step < total_updates_phase1:
        return lr_lambda_phase1(step, total_updates_phase1=total_updates_phase1)
    else:
        return lr_lambda_phase2(step - total_updates_phase1, total_updates_phase2=total_updates_phase2)


# https://arxiv.org/pdf/2312.03876.pdf
def lr_lambda_phase1(epoch, num_epochs=100, warmup_epochs=10):
    total_epochs = num_epochs - warmup_epochs

    if epoch < warmup_epochs:
        return epoch / warmup_epochs
    else:
        progress = (epoch - warmup_epochs) / total_epochs
        return 0.5 * (1 + math.cos(math.pi * progress))


class CosineAnnealingWarmupRestarts(LRScheduler):
    """
    optimizer (Optimizer): Wrapped optimizer.
    first_cycle_steps (int): First cycle step size.
    cycle_mult(float): Cycle steps magnification. Default: -1.
    max_lr(float): First cycle's max learning rate. Default: 0.1.
    min_lr(float): Min learning rate. Default: 0.001.
    warmup_steps(int): Linear warmup step size. Default: 0.
    gamma(float): Decrease rate of max learning rate by cycle. Default: 1.
    last_epoch (int): The index of last epoch. Default: -1.
    """

    def __init__(
        self,
        optimizer: torch.optim.Optimizer,
        first_cycle_steps: int,
        cycle_mult: float = 1.0,
        max_lr: float = 0.1,
        min_lr: float = 0.001,
        warmup_steps: int = 0,
        gamma: float = 1.0,
        last_epoch: int = -1,
    ):
        assert warmup_steps < first_cycle_steps
        self.first_cycle_steps = first_cycle_steps  # first cycle step size
        self.cycle_mult = cycle_mult  # cycle steps magnification
        self.base_max_lr = max_lr  # first max learning rate
        self.max_lr = max_lr  # max learning rate in the current cycle
        self.min_lr = min_lr  # min learning rate
        self.warmup_steps = warmup_steps  # warmup step size
        self.gamma = gamma  # decrease rate of max learning rate by cycle

        self.cur_cycle_steps = first_cycle_steps  # first cycle step size
        self.cycle = 0  # cycle count
        self.step_in_cycle = last_epoch  # step size of the current cycle

        super(CosineAnnealingWarmupRestarts, self).__init__(optimizer, last_epoch)

        # set learning rate min_lr
        self.init_lr()

    def init_lr(self):
        self.base_lrs = []
        for param_group in self.optimizer.param_groups:
            param_group["lr"] = self.min_lr
            self.base_lrs.append(self.min_lr)
        self._last_lr = [self.min_lr] * len(self.optimizer.param_groups)

    def get_lr(self):
        if self.step_in_cycle == -1:
            return self.base_lrs
        elif self.step_in_cycle < self.warmup_steps:
            return [
                (self.max_lr - base_lr) * self.step_in_cycle / self.warmup_steps + base_lr for base_lr in self.base_lrs
            ]
        else:
            return [
                base_lr
                + (self.max_lr - base_lr)
                * (
                    1
                    + math.cos(
                        math.pi * (self.step_in_cycle - self.warmup_steps) / (self.cur_cycle_steps - self.warmup_steps)
                    )
                )
                / 2
                for base_lr in self.base_lrs
            ]

    def step(self, epoch=None):
        if epoch is None:
            epoch = self.last_epoch + 1
            self.step_in_cycle = self.step_in_cycle + 1
            if self.step_in_cycle >= self.cur_cycle_steps:
                self.cycle += 1
                self.step_in_cycle = self.step_in_cycle - self.cur_cycle_steps
                self.cur_cycle_steps = (
                    int((self.cur_cycle_steps - self.warmup_steps) * self.cycle_mult) + self.warmup_steps
                )
        else:
            if epoch >= self.first_cycle_steps:
                if self.cycle_mult == 1.0:
                    self.step_in_cycle = epoch % self.first_cycle_steps
                    self.cycle = epoch // self.first_cycle_steps
                else:
                    n = int(
                        math.log(
                            (epoch / self.first_cycle_steps * (self.cycle_mult - 1) + 1),
                            self.cycle_mult,
                        )
                    )
                    self.cycle = n
                    self.step_in_cycle = epoch - int(
                        self.first_cycle_steps * (self.cycle_mult**n - 1) / (self.cycle_mult - 1)
                    )
                    self.cur_cycle_steps = self.first_cycle_steps * self.cycle_mult ** (n)
            else:
                self.cur_cycle_steps = self.first_cycle_steps
                self.step_in_cycle = epoch

        self.max_lr = self.base_max_lr * (self.gamma**self.cycle)
        self.last_epoch = math.floor(epoch)
        for param_group, lr in zip(self.optimizer.param_groups, self.get_lr()):
            param_group["lr"] = lr
        self._last_lr = [group["lr"] for group in self.optimizer.param_groups]  # for get_last_lr(), as LRScheduler does


def annealed_probability(epoch, max_epochs=100, min_probability=0.01, max_probability=1.0):
    """
    Anneal the termination probability from 1 to a small value.

    Parameters:
    - epoch: The current epoch.
    - max_epochs: The maximum number of epochs for annealing.
    - min_probability: The minimum termination probability.
    - max_probability: The maximum termination probability.

    Returns:
    - termination_probability: The annealed termination probability.
    """

    # Linear annealing schedule
    termination_probability = 1.0 - (epoch / max_epochs) * (1.0 - min_probability)

    # Ensure termination_probability is between min_probability and max_probability
    termination_probability = max(termination_probability, min_probability)
    termination_probability = min(termination_probability, max_probability)

    return termination_probability


if __name__ == "__main__":
    import matplotlib.pyplot as plt

    num_epochs = 100
    batches_per_epoch = 500
    learning_rate = 1e-3

    model = torch.nn.Sequential(*[torch.nn.Linear(1, 2)])

    optimizer = torch.optim.AdamW(model.parameters(), learning_rate)

    # Assume optimizer is the optimizer you are using
    scheduler = CosineAnnealingWarmupRestarts(
        optimizer,
        first_cycle_steps=batches_per_epoch,
        cycle_mult=6.0,
        max_lr=learning_rate,
        min_lr=1e-3 * learning_rate,
        warmup_steps=batches_per_epoch - 1,
        gamma=0.7,
    )

    lr_values = []

    for epoch in range(num_epochs):
        for batch in range(batches_per_epoch):
            optimizer.step()  # Update parameters
            scheduler.step()  # Update learning rate
            lr_values.append(optimizer.param_groups[0]["lr"])

    # Plot learning rate
    plt.plot(lr_values)
    plt.xlabel("Batch update")
    plt.ylabel("Learning rate")
    plt.show()
