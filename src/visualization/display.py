import matplotlib.pyplot as plt


def print_prediction(prediction: dict, ground_truth: dict):
    """
    Print a formatted prediction summary to the console.

    Args:
        prediction   (dict): Keys: brand, brand_conf, model, model_conf, generation.
        ground_truth (dict): Keys: brand, model, year.
    """

    print("\n==============================")
    print("PREDICTION")
    print(f"Brand:  {prediction['brand']} ({prediction['brand_conf']*100:.2f}%)")
    print(f"Model:  {prediction['model']} ({prediction['model_conf']*100:.2f}%)")
    print(f"Compatible visual generation: {prediction['generation']}")
    print("\nGROUND TRUTH")
    print(f"Brand:  {ground_truth['brand']}")
    print(f"Model:  {ground_truth['model']}")
    print(f"Year:   {ground_truth['year']}")
    print("==============================\n")


def show_prediction(image_tensor, prediction: dict, ground_truth: dict):
    """
    Display the input image with prediction and ground truth overlaid.

    Args:
        image_tensor (Tensor): Image tensor (C, H, W).
        prediction   (dict):   Prediction output.
        ground_truth (dict):   Ground truth labels.
    """

    img_np = image_tensor.permute(1, 2, 0).cpu().numpy()

    plt.figure(figsize=(8, 8))
    plt.imshow(img_np)
    plt.title(
        f"Prediction: {prediction['brand']} {prediction['model']} "
        f"({prediction['model_conf']*100:.1f}%)\n"
        f"Visual Generation: {prediction['generation']}\n"
        f"Ground Truth: {ground_truth['brand']} "
        f"{ground_truth['model']} {ground_truth['year']}"
    )
    plt.axis("off")
    plt.tight_layout()
    plt.show()
