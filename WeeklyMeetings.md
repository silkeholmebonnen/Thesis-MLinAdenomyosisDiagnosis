# Silke's Weekly Meeting Notes

- [8 December 2026](#date-8-december-2026)
- [1 December 2026](#date-1-december-2026)
- [26 November 2026](#date-26-november-2026)
- [10 November 2026](#date-10-november-2026)
- [3 November 2026](#date-3-november-2026)
- [20 October 2026](#date-20-october-2026)
- [6 October 2026](#date-6-october-2026)
- [29 September 2026](#date-29-september-2026)
- [22 September 2026](#date-22-september-2026)
- [10 September 2026](#date-10-september-2026)
- [1 September 2026](#date-1-september-2026)
- [Template](#date-template)

## Date: 8 December 2026

#### What did you achieve?

- Rewrote the introduction
- I added the background section to describe adenomyosis.
- Other changes based on your feedback

#### What did you struggle with?

- It is hard to clearly define the problem

#### What would you like to work on next week?

- Trying to train the best models for each musa feature on the de-duplicated dataset, to see how much it changes
- Keep writing

#### Where do you need help from Veronika?

- Is the split between intro, background and related work as you would expect?
- Now I included accuracy and sensitivity as the performance scores from the other papers in the related work section? The scores that they both report in their papers are sensitivity, accuracy and F1 score
- Do you want to take a quick look at the intro?
- David said that dataset characteristics is a part of the results, but you disagree?
- Methods structure
    - Dataset
    - Experimental Overview
    - CNN
    - ViT
    - Experimental Design (same structure as the results, explaining each experiment)
- scikit learn and pytorch lightning in references?
- Is annotation section in the discussion more clear now?


#### Any other topics

This space is yours to add to as needed.

#### Meeting agreements

- Replace with what you agreed on in the meeting

## Date: 1 December 2026

#### What did you achieve?

- Report writing and plotting

#### What did you struggle with?

- Writing...

#### What would you like to work on next week?

- Modify based on your feedback from reading the draft
- Write conclusion and abstract
- Include a table in the appendix of all results
    - Next step after this is to get feedback from David and Luisa

#### Where do you need help from Veronika?

- I made a plot showing the difference between validation and test AUC, but I have not included in the report yet. Sometimes the test AUC is higher than the validation AUC, which surprised me. Should I include this, and why do you think the test AUC is higher than the validation AUC?
- I was thinking to make a set of random annotations and modify the codebase to make it work for the [open access 3D volumes](https://github.com/UL-FRI-LGM/UterUS). Do you think this a good idea?

#### Any other topics

- N/A

#### Meeting agreements

- Replace with what you agreed on in the meeting

## Date: 26 November 2026

#### What did you achieve?

- Cleaned the test set from duplicates and scans from patients appearing in the development set
- Report writing and making plots

#### What did you struggle with?

- The dataset surprise...
- How to present my results in the best way

#### What would you like to work on next week?

- Finishing the draft before Wednesday

#### Where do you need help from Veronika?

- Do you agree with the approach of removing the scans from the test set? The cleaned test set has 56 scans and approximately the same MUSA feature prevalence as in the development set
    - I will/did run the models on both the cleaned test set and the original test set
- Should I include plots from every experiment or is it okay to just mention the results for some? e.g. the 2.5D experiment

#### Any other topics

- N/A

#### Meeting agreements

- Replace with what you agreed on in the meeting

## Date: 10 November 2026

#### What did you achieve?

- Made visualization of impact of training dataset size on performance
    - Performance decrease with when training set size decrease for globular, but is more steady for fan shaped
- Made an updated visualization of my frozen feature extraction classification pipeline (you can see it in overleaf)
    - Should I also make one for 3D resnet? I feel like it is so straight forward that it does not make sense.
- Tried to get an overview of my results and the best way to structure them and visualize them

#### What did you struggle with?

- How to structure the results.
    - Which results should be included? Some "initial experimental results" of number of slices, 2.5D, slicing axis, that I only have run for 2 MUSA features (irregular jz, and globular), and then the "final results" that compare 3D resnet to frozen vision transformers for all MUSA features and vision transformers.

#### What would you like to work on next week?

- Writing results section

#### Where do you need help from Veronika?

- How would you suggest that I structure my results?
- How would you suggest that I present my results? Table? Visualizations?

#### Any other topics

- In my meeting with David and Luisa we talked about other ways to check that the noise to signal ratio is a problem for the local MUSA features. David suggested to get a estimated segmentation of the uterus by blowing up the uterine cavity segmentation that they have, to decrease the noise in the scan. However I don't feel like this is something I should prioritize right now because of the limited time.

#### Meeting agreements

- Replace with what you agreed on in the meeting

## Date: 3 November 2026

#### What did you achieve?

- Implemented a 3D resnet model pretrained on 23 medical image dataset of MRI and CT scans (MedicalNet)
    - Overall worse performance than the frozen ViTs
    - Similar pattern in performance, global features have higher performance than local
- Report writing

#### What did you struggle with?

- There has been a high load on the gefion computer, so everyone at Hvidovre has hardly been able to run anything, including me. It has been very frustrating.

#### What would you like to work on next week?

- Finetuned ViTs, already started
- Cleaning up the codebase and exporting it

#### Where do you need help from Veronika?

- A month ish left until I should submit a draft to you. How much new do you think I should start before?
- When can I start computing the results on the test set? Should I compute it for each model in the cross validation to get the variability in the results?

#### Any other topics

- I am feeling a little "hopeless". I have the feeling that the dataset is just too small to be able to detect the local MUSA features. My last little hope is the fine tuned ViTs, but I will be surprised if it turns out a lot better than the other results.

#### Meeting agreements

- Replace with what you agreed on in the meeting

## Date: 20 October 2026

#### What did you achieve?

- Swin transformer feature extractor
- Neural network attention classification layer (multiple instance learning)
- Saw an ultrasound scan being performed
- Talked to a doctor about the MUSA features
    - Made me think more about why some of the MUSA features are performing better than others at the moment
        - Global is performing better because it is affecting more of the image. Asymmetrical is not performing as well as expected, maybe because of the lower prevalence (only 11%).
        - Local MUSA features might be vanished in the feature extraction, both because of image downsizing and because ViT uses fixed 16x16 patch size. I thought swin would perform better because it starts with smaller patches (4x4 pixels) and uses shifted windows, but it has similar performance.
        - If the local features were not vanished after the feature extraction step, then I would assume that the attention layer would improve the performance, but it does not.
        - Performance is not increased when using the attention layer for global MUSA features either. This could be either because the features are global so they are present in most slices, when only looking at the middle 200, or because the attention layer does not learn anything valuable. Do you agree with this?

#### What did you struggle with?

- I thought about how to view the hyper parameter problem as a research problem, but I decided to pause this for now since I thought there were more interesting things to explore. Is that okay?

#### What would you like to work on next week?

- Read about small object classification
- Potentially:
    - ResNet, 3D and 2D
    - Hyper parameter tuning

#### Where do you need help from Veronika?

- Any suggestions on research related to small object classification (I don't know if this is the correct term)

#### Any other topics

- Inter annotator agreement is low when they compared 2 annotators. Cohens kappa values between -0.03 and 0.4 for the different MUSA features. The annotations we use is only from one annotator (the annotator with the highest intra annotator agreement), but I think it also shows that it is a difficult thing even for experts to classify

#### Meeting agreements

- Replace with what you agreed on in the meeting

## Date: 6 October 2026

#### What did you achieve?

- Used all features in meta data model -> did not perform better
- Plotted embedding on val set using tsne on dev set -> true and false labels looks more seperated
- Plotted tsne using hospital and probe labels
    - You can see different clusters
- Plotted distance matrix, but there were too many entries to show something meaningful
- Extracted features for all slices in all volumes
    - Made tsne plots of a single volume where each dot is a slice. Labels are every 50 point to see if closer points are more similar
- They had masks of the uterine cavity for ~100 volumes. I used these masks to check how far the uterus center is from the volume center
    - Mean percentage absolute offset from middle: 4.25%
    - Std percentage absolute offset from middle: 2.80%
    - Max percentage absolute offset from middle: 12.36%
    - Mean absolute offset from middle: 24.19 voxels
    - Std absolute offset from middle: 15.86 voxels
    - Max absolute offset from middle: 70.58 voxels
- Wrote introduction first draft and writing related work
- Extracted code and plots from Gefion to this github repo

#### What did you struggle with?

- N/A

#### What would you like to work on next week?

- Write first part of the result section
- Understand more about the MUSA features and what they look like on the ultrasound scan
    - I will get help from someone from the Hospital about this

#### Where do you need help from Veronika?

- I have a lot of plots now. Which ones would be the most interesting to show in the report?
- Should I have a related work section? Or should I just mention my research project in the introduction?
- Comments in overleaf

#### Any other topics

- N/A

#### Meeting agreements

- Replace with what you agreed on in the meeting

## Date: 29 September 2026

#### What did you achieve?

- Made distance matrix of posteriers per scan.
    - Made t-sne plot using the distance matrix
- Made plots of the mean posteriers of positives, negatives, and plots based on the 10 best and worst performing postives and negatives
- Made plot of number of scans per patient
- Included variability in the max depth random forest plot
- Checked the performance of models trained only on data from one hospital
    - Hillerød performs worse than Herlev and Hvidovre
        - I have asked if there is something different about Hillerøds scanning setup
    - Dev set: 9 scans from Odense, 626 from Hvidovre, 190 from Herlev, 284 from Hillerød
    - Test set: 0 scans from Odense, 61 from Hvidovre, 23 from Herlev, 38 from Hillerød
- Tried using 200 slices evenly spread out across the middle 80% of the scan -> did not perform better
- Tried feature extraction using 2.5D: Did not perform better
    - Tried 2 different approaches:
        - The 3 channels being the x,y,z axis -> pad to make 3 slices the same size
            - Worse performance
        - The 3 channels being the previous, current, and next slice
            - Similar performance
- Made a model using the meta data -> AUC around 0.61
    - over 600 meta data columns. I excluded IDs and dropped columns with more than 50% nan values, and then used used 20 most correlating column
    - AUC per musa:
        - irregular jz: AUC 0.61
        - globular: AUC 0.62
        - fan shaped: AUC 0.613


#### What did you struggle with?

- What I should do with the distance matrix, other than using the musa label when plotting using tsne

#### What would you like to work on next week?

- Plotting extracted features using tsne
- Maybe:
    - Try to include the feature extraction models in training
    - Try different models (e.g. Swin transformer)

#### Where do you need help from Veronika?

- What else should I do with the distance matrix?
- What do you see as the next steps?

#### Any other topics

- I think it is hard to write the introduction again but differently...

#### Meeting agreements

- Talk to David and Luisa about next steps
- Use all features in meta data model
- Plot embedding on validation set where dev set is used to make tsne embedding
- Plot tsne using hospital labels
- Plot distance matrix

## Date: 22 September 2026

#### Who did you help this week?

- N/A

#### Who helped you this week?

- N/A

#### What did you achieve?

- Implemented the ultrasam feature extractor
- Tried random forrest and logistic regression
- Slicing in the sagittal view using the 200 middle slices
- Plotted the result for all volume slices
- Split the dataset into a development set and a test set
- Wrote some initial notes for methods section in overleaf
    - Currently working on a visualization for it
- Storing posteriers and brier score to metrics section

#### What did you struggle with?

- Plotted the results of random forrest with different max depths, but it did not look as expected + random forrest takes a long time to run
- How to aggregate the results of each slice into one result for the volume. Now I just use the mean of all the slices, but this might not be the best way?

#### What would you like to work on next week?

- Find better hyperparameters for the classification models
- Feature extraction -> Slicing
- Write more on the methods section and finishing the visualization
- Implement the model based on meta data

#### Where do you need help from Veronika?

- Show plots for results per slices -> whats the best way to aggregate?
- How to slice when the volumes have different dimensions

#### Any other topics

- N/A

#### Meeting agreements

- Make a distance matrix of the postiers from the scans
    - Visualize using t-ssne
- Make a plot of number of scans per patient
- Include variability in the random forest per depth plot (error bar)

## Date: 10 September 2026

#### Who did you help this week?

- N/A

#### Who helped you this week?

- Luisa helped with various questions related to working on gefion

#### What did you achieve?

- Read the USF-MAE and UltraSam papers
- Added the functionality to extract features using the USF-MAE model
    - Tried to run the full pipeline using these features which gave higher AUC scores for 3/8 musa features, 1/8 was the same and 4/8 was better with DINOv3
- Found out that we were slicing in the transversal view, which is most likely not optimal
    - Plotted some volumes to try to find out which axis corresponds to the sagital view
    - Extracted features using the sagittal view which is giving better results for some musa features

#### What did you struggle with?

- Gefion shutting down while working
- Deciding how to make the create the models from the papers (e.g. using timm, mmpretrain or facebook-mae)
    - I think I will end up using timm for all 3, and load the weights from the paper into the model

#### What would you like to work on next week?

- Add functionality to extract features using the UltraSam model, and test it
- Experiment more with slicing
    - Now we use all slices and use mean pooling
    - When you look at the slices it seems like the middle 3rd is the most relevant, maybe just use this?
    - Maybe use max pool instead of average?
    - Maybe use different slicing views at the same time?
- Try plotting the extracted features using dimensionality reduction
- Try random forrest

#### Where do you need help from Veronika?

- How directly can I use my research paper in my thesis?
- Any suggestions related to slicing?
- Loss in multi label classifier

#### Any other topics

- The 23rd works. Do you have time between 13 and 15?

#### Meeting agreements

- Make an external test set that will only be used for testing at the end of the thesis
    - Add this to the methodology
- Make a visualization of the setup (train test split, feature extractor models used, classification model ect) that can be added to the thesis
- Make a github/gitlab repo that will be accesible by Veronika and censor, that is updated regularly
- Do not use their excisting code, make everything from scratch
- Do not use the average feature vector of all slices. Have one feature vector per slice that will be input to the classification model



## Date: 1 September 2026

#### Who did you help this week?

- N/A

#### Who helped you this week?

- Luisa from COPL

#### What did you achieve?

- Watched youtube videos about transformers and vision transformers
- Read the paper attention is all you need
- First day at Hvidovre
    - I got my computer and I have access to everything
    - Update on their status:
        - Multi label -> A binary model per MUSA feature
        - Pretrained vision transformer feature extractor (not finetuned on their data at the moment)
        - Logistic regression classifier
        - They are currently using this vision transformer as the feature extractor: https://arxiv.org/abs/2508.10104
        - They want me to try these two and see how they compare
            - https://link.springer.com/article/10.1007/s11548-025-03517-8
            (not to be confused with [this](https://www.sciencedirect.com/science/article/abs/pii/S0957417425038382) paper that has a similar name )
            - https://www.sciencedirect.com/science/article/pii/S1746809426008670?via%3Dihub
        - Accuracy is currently around 0.6 for most of the MUSA features but one perform better, around 0.8

#### What did you struggle with?

- I find transformers hard to fully grasp but I have gotten a much better understanding of them this week

#### What would you like to work on next week?

- Read the 3 papers
- Get an overview of the code base

#### Where do you need help from Veronika?

- Do you think a comparison of the 3 models is a good starting point?

#### Any other topics

- Overall timeline. Is it realistic to hand in before christmas?
- When will we know exam date?


## Date: Template

#### Who did you help this week?

- Replace this text with a one/two sentence description of who you helped this week and how.

#### Who helped you this week?

- Replace this text with a one/two sentence description of who helped you this week and how.

#### What did you achieve?

- Replace this text with a bullet point list of what you achieved this week.
- It's ok if your list is only one bullet point long!

#### What did you struggle with?

- Replace this text with a bullet point list of where you struggled this week.
- It's ok if your list is only one bullet point long!

#### What would you like to work on next week?

- Replace this text with a bullet point list of what you would like to work on next week.
- It's ok if your list is only one bullet point long!
- Try to estimate how long each task will take.

#### Where do you need help from Veronika?

- Replace this text with a bullet point list of what you need help from Veronika on.
- It's ok if your list is only one bullet point long!
- Try to estimate how long each task will take.

#### Any other topics

This space is yours to add to as needed.

## Date: Template

#### What did you achieve?

- Replace this text with a bullet point list of what you achieved this week.
- It's ok if your list is only one bullet point long!

#### What did you struggle with?

- Replace this text with a bullet point list of where you struggled this week.
- It's ok if your list is only one bullet point long!

#### What would you like to work on next week?

- Replace this text with a bullet point list of what you would like to work on next week.
- It's ok if your list is only one bullet point long!
- Try to estimate how long each task will take.

#### Where do you need help from Veronika?

- Replace this text with a bullet point list of what you need help from Veronika on.
- It's ok if your list is only one bullet point long!
- Try to estimate how long each task will take.

#### Any other topics

This space is yours to add to as needed.

#### Meeting agreements

- Replace with what you agreed on in the meeting