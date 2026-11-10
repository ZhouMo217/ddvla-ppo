"""RLinf extension module: ``export RLINF_EXT_MODULE=ddvla_ppo.rlinf_ext``.

RLinf imports this module in every Ray worker and calls ``register()``, so ``model_type: ddvla`` is
available wherever the model is built (registration in the driver alone does not reach workers).
"""


def register() -> None:
    from rlinf.models import register_model

    from ddvla_ppo.policy import build_ddvla

    register_model("ddvla", build_ddvla, category="embodied")

    from ddvla_ppo.lr_warmup import install as install_lr_warmup

    install_lr_warmup()

    from ddvla_ppo.adaptive_lr import install as install_adaptive_lr

    # No-op unless actor.optim.adaptive_lr is set.
    install_adaptive_lr()

    import os

    if os.environ.get("DDVLA_SYNC_DUMP_DIR"):
        from ddvla_ppo.sync_dump import install

        install()

    if os.environ.get("DDVLA_EVAL_EPISODES_DIR"):
        from ddvla_ppo.eval_episodes import install as install_episode_log

        install_episode_log()

    if os.environ.get("DDVLA_KL_TRACE_DIR"):
        from ddvla_ppo.kl_trace import install as install_kl_trace

        install_kl_trace()

    if os.environ.get("DDVLA_SUITE_LIMITS") == "1":
        from ddvla_ppo.libero_suites import install_suite_limits

        install_suite_limits()

        # No-op unless env.train.task_weights is set.
        from ddvla_ppo.task_weights import install as install_task_weights

        install_task_weights()

    if os.environ.get("DDVLA_FAST_SETTLE") == "1":
        from ddvla_ppo.libero_speed import install as install_fast_settle

        install_fast_settle()

    if os.environ.get("DDVLA_EVAL_FAST_SCHED") == "1":
        from ddvla_ppo.libero_speed import install_eval_sched

        install_eval_sched()

    # Training-speed patches (ddvla_ppo.train_speed), each off unless its variable is "1".
    if os.environ.get("DDVLA_PARALLEL_RECONF") == "1":
        from ddvla_ppo.train_speed import install_parallel_reconfigure

        install_parallel_reconfigure()

    if os.environ.get("DDVLA_TRAIN_IDLE_SKIP") == "1":
        from ddvla_ppo.train_speed import install_train_idle_skip

        install_train_idle_skip()

    if os.environ.get("DDVLA_COMPACT_TRAIN") == "1":
        from ddvla_ppo.train_speed import install_compact_train

        install_compact_train()

    if os.environ.get("DDVLA_EVAL_MMAP_LOAD") == "1":
        from ddvla_ppo.mmap_load import install as install_mmap_load

        install_mmap_load()

    if os.environ.get("DDVLA_EVAL_TIMING_DIR"):
        from ddvla_ppo.eval_timing import install as install_timing

        install_timing()
