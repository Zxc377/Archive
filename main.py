from fastapi import FastAPI,HTTPException,File,UploadFile
import torch
import torch.nn as nn
import torchvision
import io
import uvicorn
from torchvision import datasets,transforms
from PIL import Image

app = FastAPI(title="Archive")

transforms = transforms.Compose([
    transforms.Resize((64,64)),
    transforms.ToTensor()])

classes = [
 'A',
 'B',
 'C',
 'D',
 'E',
 'F',
 'G',
 'H',
 'I',
 'J',
 'K',
 'L',
 'M',
 'N',
 'O',
 'P',
 'Q',
 'R',
 'S',
 'T',
 'U',
 'V',
 'W',
 'X',
 'Y',
 'Z',
 'del',
 'nothing',
 'space']


class Archive(nn.Module):
    def __init__(self):
        super().__init__()

        self.first = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
        )
        self.second = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * 8 * 8, 256),
            nn.ReLU(),
            nn.Linear(256, 29)
        )

    def forward(self, x):
        x = self.first(x)
        x = self.second(x)
        return x


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model =Archive().to(device)
model.load_state_dict(torch.load("archiv.pth", map_location=device))
model.eval()


@app.post("/predict")
async def create(image: UploadFile = File(...)):
    image = Image.open(io.BytesIO(await image.read())).convert("RGB")
    tensor = transforms(image).unsqueeze(0)


    with torch.no_grad():
        output = model(tensor).argmax(1).item()
        result = classes[output]

        return { "Answer":result}


if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8000)