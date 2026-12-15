"""Inkling integration from furiosa-opt-vllm 0.1.0+inkling.a729b61."""


def register_inkling_config():
    from .inkling import register_config
    register_config()
