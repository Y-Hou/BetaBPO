"""βBPO hooks and options for slime."""

ROLLOUT_LOG = "src.reasoning.methods.beta_bpo.rollout_log.log_rollout_data"


def training_args(args):
    return (
        "--custom-rm-path", "src.reasoning.methods.beta_bpo.reward_fn.reward_fn",
        "--custom-reward-post-process-path", "src.reasoning.methods.beta_bpo.reward_post_process.reward_post_process",
        "--custom-pg-loss-reducer-function-path", "src.reasoning.methods.beta_bpo.loss_reducer.get_pg_loss_reducer",
        "--loss-type", "policy_loss",
        "--eps-clip-high", args.eps_clip,
        "--disable-rewards-normalization",
    )
