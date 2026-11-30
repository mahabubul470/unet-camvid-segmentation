# U-Net semantic segmentation on CamVid

Undergraduate thesis work (BSc Computer Science & Engineering, American International University-Bangladesh):
a modified U-Net for semantic segmentation of street scenes, trained on the CamVid dataset as groundwork for
segmenting congested Dhaka traffic.

Notebook: [`unet_camvid_segmentation.ipynb`](unet_camvid_segmentation.ipynb) (TensorFlow / Keras, run on Google Colab with a GPU).

## Data

[CamVid](http://mi.eng.cam.ac.uk/research/projects/VideoRec/CamVid/): 32 classes, 369 training, 100 validation
and 232 test images, resized to 256 x 256. The dataset is not included in this repository. The notebook expects
the usual `train`, `train_labels`, `val`, `val_labels`, `test`, `test_labels` folders and `class_dict.csv`.

## Model

A U-Net with these changes from the original (Ronneberger et al., 2015):

- One extra level: five encoder blocks (64 to 1024 filters) and a 2048-filter bottleneck
- Batch normalisation after every convolution
- Same padding, so the output matches the input size and skip connections need no cropping
- 32-class softmax output
- Loss: binary cross-entropy plus Dice loss; metrics: IoU and Dice

Training: Adam (learning rate 1e-4), early stopping, learning rate halved on plateau, best checkpoint saved.
Images and masks are augmented with the same random seed so they stay aligned.

## Results

| Split | IoU | Dice |
|---|---|---|
| Validation (best epoch) | 0.65 | 0.79 |
| Test (160 images) | 0.59 | 0.74 |

IoU and Dice here are pooled over all pixels and classes, not averaged per class.

## What I would change today

- Use categorical cross-entropy: the binary cross-entropy is set up for logits but receives softmax output
- Report mean IoU per class, so small classes such as poles and signs are not hidden by road and sky
- Use a pretrained encoder (for example ResNet): about 124M parameters is far too many for 369 training images
- Fix the repeated encoder lines in `build_unet` (harmless, since unused layers are not part of the model)
