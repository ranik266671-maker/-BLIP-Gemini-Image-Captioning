import os
import json

from model.blip_model import BLIPCaptionGenerator
from gemini_model import GeminiCaptionEnhancer


print("Loading BLIP Model...")
blip_model = BLIPCaptionGenerator()

print("\nLoading Gemini...")
gemini_model = GeminiCaptionEnhancer()


image_folder = "dataset/val2017"
output_file = "outputs/predictions.json"

images = sorted([
    file for file in os.listdir(image_folder)
    if file.lower().endswith((".jpg", ".jpeg", ".png"))
])[:20]

os.makedirs("outputs", exist_ok=True)

# Load previous predictions
if os.path.exists(output_file):
    with open(output_file, "r", encoding="utf-8") as file:
        predictions = json.load(file)
else:
    predictions = []

processed_ids = {
    item["image_id"] for item in predictions
}

for index, image in enumerate(images, start=1):

    image_id = int(os.path.splitext(image)[0])

    if image_id in processed_ids:
        print(f"\nSkipping already processed image: {image}")
        continue

    image_path = os.path.join(image_folder, image)

    print(f"\nProcessing Image {index}/20: {image}")

    # Generate BLIP caption
    blip_caption = blip_model.generate_caption(image_path)
    print("BLIP Caption:", blip_caption)

    # Generate Gemini caption
    try:
        gemini_caption = gemini_model.enhance_caption(blip_caption)
        print("Gemini Caption:", gemini_caption)
        status = "success"

    except Exception as error:
        print("Gemini temporarily unavailable:", error)
        print("Using BLIP caption instead.")

        gemini_caption = blip_caption
        status = "fallback"

    predictions.append({
        "image_id": image_id,
        "blip_caption": blip_caption,
        "caption": gemini_caption,
        "status": status
    })

    # Save after every image
    with open(output_file, "w", encoding="utf-8") as file:
        json.dump(predictions, file, indent=4)

    print("Prediction saved!")


print("\nCaption generation completed!")
print("Total saved predictions:", len(predictions))
print("File:", output_file)