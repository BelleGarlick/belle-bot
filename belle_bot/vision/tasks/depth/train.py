from belle_bot.vision.tasks.depth.loss import OptimizedVaeLoss
from belle_bot.vision.tasks.utils.models import VisualCortexStepArgs

loss_fn = OptimizedVaeLoss()


def perform_step(args: VisualCortexStepArgs):
    loss_fn.to(args.device)
    depth_x = args.batch['depth_input'].to(args.device)
    latents_x = args.batch['latents'].to(args.device)
    depth_y = args.batch['depth'].to(args.device)

    # pred_y, mu, logvar = args.model(depth_x, latents_x)
    pred_y = args.model(depth_x, latents_x)

    # return loss_fn(pred_y, mu, logvar, depth_y)
    return loss_fn(pred_y, depth_y)
