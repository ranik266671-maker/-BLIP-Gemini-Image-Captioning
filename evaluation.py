import os
import json
import nltk

from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction
from nltk.translate.meteor_score import meteor_score
from pycocotools.coco import COCO

from model.blip_model import BLIPCaptionGenerator


# NLTK resources
nltk.download("wordnet")
nltk.download("omw-1.4")


# File paths
ANNOTATION_FILE = "dataset/annotations/captions_val2017.json"
PREDICTION_FILE = "outputs/predictions.json"
IMAGE_FOLDER = "dataset/val2017"


# Load COCO annotations
print("Loading COCO annotations...")
coco = COCO(ANNOTATION_FILE)


# Load predictions
with open(PREDICTION_FILE, "r", encoding="utf-8") as file:
    predictions = json.load(file)

if not predictions:
    raise ValueError("No predictions found!")


# Check missing BLIP captions
missing_blip = any(
    not prediction.get("blip_caption")
    for prediction in predictions
)

blip_model = None

if missing_blip:
    print("\nLoading BLIP model to generate missing captions...")
    blip_model = BLIPCaptionGenerator()


# Metric lists
blip_bleu_scores = []
blip_meteor_scores = []

gemini_bleu_scores = []
gemini_meteor_scores = []

smooth = SmoothingFunction().method1


# Evaluation loop
for index, prediction in enumerate(predictions, start=1):

    image_id = prediction["image_id"]

    print(f"\nEvaluating image {index}/{len(predictions)}")

    # Reference captions
    references = coco.imgToAnns.get(image_id, [])

    if not references:
        print("References not found:", image_id)
        continue

    reference_tokens = [
        annotation["caption"].lower().split()
        for annotation in references
    ]

    # Generate missing BLIP caption
    blip_caption = prediction.get("blip_caption", "")

    if not blip_caption.strip():

        image_name = str(image_id).zfill(12) + ".jpg"
        image_path = os.path.join(IMAGE_FOLDER, image_name)

        if not os.path.exists(image_path):
            print("Image not found:", image_path)
            continue

        blip_caption = blip_model.generate_caption(image_path)

        prediction["blip_caption"] = blip_caption

    # BLIP evaluation
    blip_tokens = blip_caption.lower().split()

    blip_bleu = sentence_bleu(
        reference_tokens,
        blip_tokens,
        smoothing_function=smooth
    )

    blip_meteor = meteor_score(
        reference_tokens,
        blip_tokens
    )

    blip_bleu_scores.append(blip_bleu)
    blip_meteor_scores.append(blip_meteor)

    # Gemini evaluation
    gemini_caption = prediction.get("caption", "")

    if not gemini_caption.strip():
        gemini_caption = blip_caption

    gemini_tokens = gemini_caption.lower().split()

    gemini_bleu = sentence_bleu(
        reference_tokens,
        gemini_tokens,
        smoothing_function=smooth
    )

    gemini_meteor = meteor_score(
        reference_tokens,
        gemini_tokens
    )

    gemini_bleu_scores.append(gemini_bleu)
    gemini_meteor_scores.append(gemini_meteor)


# Save updated predictions
with open(PREDICTION_FILE, "w", encoding="utf-8") as file:
    json.dump(predictions, file, indent=4)


# Check results
if not blip_bleu_scores:
    raise ValueError("No valid images were evaluated!")


# Calculate averages
blip_bleu_avg = sum(blip_bleu_scores) / len(blip_bleu_scores)
blip_meteor_avg = sum(blip_meteor_scores) / len(blip_meteor_scores)

gemini_bleu_avg = sum(gemini_bleu_scores) / len(gemini_bleu_scores)
gemini_meteor_avg = sum(gemini_meteor_scores) / len(gemini_meteor_scores)


# Display results
print("\n========== EVALUATION RESULTS ==========")

print("\nBLIP Model")
print("BLEU Score:", round(blip_bleu_avg, 4))
print("METEOR Score:", round(blip_meteor_avg, 4))

print("\nBLIP + Gemini Model")
print("BLEU Score:", round(gemini_bleu_avg, 4))
print("METEOR Score:", round(gemini_meteor_avg, 4))

print("\nImages Evaluated:", len(blip_bleu_scores))


# Save results
os.makedirs("outputs", exist_ok=True)

with open(
    "outputs/evaluation_results.txt",
    "w",
    encoding="utf-8"
) as file:

    file.write("BLIP Model\n")
    file.write(f"BLEU Score: {blip_bleu_avg:.4f}\n")
    file.write(f"METEOR Score: {blip_meteor_avg:.4f}\n")

    file.write("\nBLIP + Gemini Model\n")
    file.write(f"BLEU Score: {gemini_bleu_avg:.4f}\n")
    file.write(f"METEOR Score: {gemini_meteor_avg:.4f}\n")

    file.write(f"\nImages Evaluated: {len(blip_bleu_scores)}\n")


print("\nEvaluation completed successfully!")
print("Results saved in outputs/evaluation_results.txt")