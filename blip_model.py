import torch
from PIL import Image
from transformers import BlipProcessor, BlipForConditionalGeneration


class BLIPCaptionGenerator:

    def __init__(self):

        self.device = "cuda" if torch.cuda.is_available() else "cpu"

        print("Loading BLIP Model...")
        print("Device:", self.device)

        self.processor = BlipProcessor.from_pretrained(
            "Salesforce/blip-image-captioning-base"
        )

        self.model = BlipForConditionalGeneration.from_pretrained(
            "Salesforce/blip-image-captioning-base"
        )

        self.model.to(self.device)
        self.model.eval()

        print("BLIP Model Loaded Successfully!")

    def generate_caption(self, image_path):

        image = Image.open(image_path).convert("RGB")

        inputs = self.processor(
            images=image,
            return_tensors="pt"
        ).to(self.device)

        with torch.no_grad():

            output = self.model.generate(
                **inputs,
                max_new_tokens=50,
                num_beams=5,
                repetition_penalty=1.5,
                no_repeat_ngram_size=3
            )

        caption = self.processor.decode(
            output[0],
            skip_special_tokens=True
        )

        return caption


if __name__ == "__main__":

    caption_model = BLIPCaptionGenerator()

    print("BLIP is ready!")