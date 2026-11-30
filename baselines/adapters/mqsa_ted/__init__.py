"""MQSA_TED baseline adapter. `register()` makes the model resolvable by RecBole (used by run.py and
baselines/run_recbole.py); the upstream code, if any, is imported only when it is called."""


def register():
    from baselines.run_recbole import REGISTER

    return REGISTER["MQSA_TED"]()
