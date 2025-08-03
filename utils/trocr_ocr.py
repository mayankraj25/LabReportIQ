import pytesseract
from PIL import Image, ImageEnhance, ImageFilter

def extract_text_tesseract(image_path):
    image = Image.open(image_path).convert("L")  # convert to grayscale
    image = image.resize((1600, 1200))  # upscale for better OCR
    image = image.filter(ImageFilter.SHARPEN)  # enhance edges
    text = pytesseract.image_to_string(image, lang='eng')
    return text.strip()

# from transformers import TrOCRProcessor, VisionEncoderDecoderModel
# from PIL import Image

# processor = TrOCRProcessor.from_pretrained("microsoft/trocr-base-printed")
# model = VisionEncoderDecoderModel.from_pretrained("microsoft/trocr-base-printed")

# def extract_text_trocr(image_path):
#     image=Image.open(image_path).convert("RGB")
#     pixel_values=processor(image,return_tensors="pt").pixel_values
#     generated_ids=model.generate(pixel_values)
#     text=processor.batch_decode(generated_ids,skip_special_tokens=True)[0]
#     return text.strip()