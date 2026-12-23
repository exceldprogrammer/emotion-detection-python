# How the emotion detection project works

## The big idea

This is **classification**: given a picture of a face, choose one of 7 labels. We use a
**pretrained** model, meaning someone already trained it on thousands of labelled faces
and we just load it and ask for predictions (this is called **inference**).

## The steps

1. **Detect** (`find_faces`): the YuNet model finds each face and 5 landmarks (eyes, nose,
   mouth corners).
2. **Align** (`alignment_matrix`): rotate, scale and move the face so its landmarks land on
   fixed positions in a 112x112 picture. The model was trained on faces lined up this way.
3. **Prepare the pixels** (`classify`): OpenCV loads colours as Blue-Green-Red but the model
   expects Red-Green-Blue, so we swap them. Then we change the range from 0..255 to -1..1.
4. **Predict**: the network returns 7 raw scores.
5. **Softmax**: turns the raw scores into probabilities that add up to 100%.

Steps 2 and 3 matter a lot. If you prepare images differently from how the model was
trained, you get no error message, just bad answers.

## The alignment maths

We want 4 unknowns: `a` and `b` (rotation and scale together) and `tx`, `ty` (movement).
Each landmark gives 2 equations, so 5 landmarks give 10 equations. That is more than we
need, so no perfect answer exists, and `np.linalg.lstsq` finds the one with the smallest
total error. This is **least squares**, the same idea as linear regression.

## Test results

Tested on 927 labelled faces from the CK+48 dataset:

| Emotion | Correct |
|---|---|
| happy | 100% |
| surprised | 94% |
| disgust | 90% |
| sad | 73% |
| fearful | 25% |
| angry | 7% |
| **Overall** | **74%** |

Angry faces were mostly called "disgust". To check that this was not a bug here, OpenCV's
own reference code was run on the angry, fearful and sad faces. It gave the same label on
281 of 294 and was just as weak on "angry", so the limit is the model. The test images
were also tiny (48x48, black and white), which makes it harder. The model's authors report
88% on a different dataset, RAF-DB.

The lesson: **one overall accuracy number can hide a class that fails badly.** Always look
at the result for each class.

## The files

- `model_files.py`: downloads the models once and checks their SHA-256 fingerprint.
- `emotion_engine.py`: all the face and emotion logic.
- `main.py`: the commands you type.
- `tests/`: checks the maths, for example that a tilted face is straightened.

## Limits

- It reads **expressions, not feelings**. A person can smile while sad. Don't use it to
  judge people, for example in hiring, exams or discipline.
- "Confidence" is the model's own score. It can be 99% sure and still wrong.

## Words to look up

pretrained model, inference, softmax, normalisation, confusion matrix, transfer learning

## Try next

1. Average the last 10 webcam frames so the label stops flickering.
2. Collect angry faces and fine-tune a model to fix the weak class.
