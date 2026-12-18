import os
from dotenv import load_dotenv
from google import genai

load_dotenv()

api_key = os.getenv("GEMINI_API_KEY")

if not api_key:
    raise ValueError("Gemini API key not found!")

client = genai.Client(api_key=api_key)


class GeminiCaptionEnhancer:

    def enhance_caption(self, blip_caption):

        response = client.models.generate_content(
            model="gemini-3.8-flash",
            contents=f"""
            Improve this image caption.

            Make it natural, clear and descriptive.
            Do not invent objects or activities.

            Original caption: {blip_caption}

            Return only the improved caption.
            """
        )

        return response.text.strip()


if __name__ == "__main__":

    enhancer = GeminiCaptionEnhancer()

    test_caption = "A dog running in a park."

    result = enhancer.enhance_caption(test_caption)

    print("Original Caption:", test_caption)
    print("Gemini Improved Caption:", result)