from belle_bot.vision.tasks.bounding_boxes.loss import YOLODistillationLoss
from belle_bot.vision.tasks.utils.models import VisualCortexStepArgs

loss_fn = YOLODistillationLoss()


def perform_step(args: VisualCortexStepArgs):
    loss_fn.to(args.device)
    batch_x = args.batch['latents'].to(args.device)
    batch_y = args.batch['bounding_boxes'].to(args.device)

    pred_y = args.model(batch_x)

    return loss_fn(pred_y, batch_y)
