from belle_bot.vision.tasks.face_detection.loss import YoloFaceLoss
from belle_bot.vision.tasks.utils.models import VisualCortexStepArgs

loss_fn = YoloFaceLoss()


def perform_step(args: VisualCortexStepArgs):
    loss_fn.to(args.device)

    latents_x = args.batch['latents'].to(args.device)
    predictions = args.model(latents_x)

    targets = [
        gt.to(args.device)
        for gt in args.batch['face_bboxes']
    ]

    return loss_fn(
        predictions['pred_obj'],
        predictions['pred_boxes'],
        targets,
    )
