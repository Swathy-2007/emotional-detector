# Dataset (FER-2013)
1. Sign in to Kaggle and open https://www.kaggle.com/datasets/msambare/fer2013
2. Click Download and save the ZIP (usually `archive.zip`) in the project folder.
3. In PowerShell, from the project folder:

       Expand-Archive -Path .\archive.zip -DestinationPath .\dataset -Force

Result:

    dataset/train/{angry,disgust,fear,happy,neutral,sad,surprise}/
    dataset/test/{angry,disgust,fear,happy,neutral,sad,surprise}/

Check the dataset page for its terms of use.
