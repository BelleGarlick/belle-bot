from belle_bot.vision.tasks.segmentation.loss import OptimizedVaeLoss


loss_fn = OptimizedVaeLoss()


def perform_step(args):
    loss_fn.to(args.device)

    batch_x = args.batch['latents'].to(args.device)
    batch_y = args.batch['segmentation'].to(args.device)

    pred_y = args.model(batch_x)

    return loss_fn(pred_y, batch_y)
