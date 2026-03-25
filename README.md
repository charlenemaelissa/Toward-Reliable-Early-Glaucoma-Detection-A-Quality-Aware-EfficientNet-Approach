# Toward-Reliable-Early-Glaucoma-Detection-A-Quality-Aware-EfficientNet-Approach


Abstract - Glaucoma is a chronic ocular disease that can lead to irreversible blindness if not detected at an early stage. However, the diagnostic process continues to face significant challenges due to image quality variations and the lack of model transparency. This study proposes an automated binary classification approach using the EfficientNet-B0 architecture, enchanted with a quality-weighted inference mechanism to improve clinical reliability. The model was developed using a specialized glaucoma dataset comprising 747 fundus images from 288 patients, utilizing a patient-level stratified split to ensure evaluation validity. To address quality fluctuations, the system automatically reduces predictive certainty or recommends image re-acquation for low-quality inputs to mitigate misdiagnosis risks. Experimental results demonstrate strong performance, achieving an accuracy of 98%, sensitivity of 99% for glaucomatous cases, and an area under the curve of 0.99. Gradient-weighted class activation mapping visualizations further confirm that the model consistently prioritizes clinically relevant features, specifically the optic disc and neuroretinal rim.

Index Terms - Clinical reliability, Deep learning, EfficienNet-B0, Glaucoma Detection


Problem Statement
Glaucomatous optic neuropathy (GON) is a chronic condition that describes damage in the retinal ganglion cells and their axons, the components that form the optic nerve [1]. This damage can lead to an irreversible vision loss and blindness if not detected early, which causes disability that prevents working and daily activities [2]. Glaucoma gets worse over time with a gradual progressive which is often asymptomatic [3]. To prevent optic nerve damage into blindness, a regular eye exam is necessary so an early diagnosis is possible [4].
Regardless of the effect this condition causes, the awareness of this condition is considerably low. 70% of people having it remain undiagnosed until it worsens [5]. This is even worse in developing countries, with 90% of the cases being undiagnosed, hindered by the lack of awareness, healthcare quality, and cost-related issues [6]. 
Current clinical diagnosis for GON relies heavily on ophthalmic examinations, such as Visual Field (VF) tests to assess functional loss and Optical Coherence Tomography (OCT) to assess nerve thickness [7]. Nonetheless, these tests are subjective [8], patients have to retake the tests multiple times to get a better visualization, and there has to be repeated visits to confirm progression. Another way of diagnosing is using Digital Fundus Images (DFI), yet the interpretation requires expertises’ presence that leads to high subjectivity and variability among practitioners [8]. 
These problems lead to a lack of sensitivity in the used early detection systems, resulting in a high number of false-positive diagnoses (data quality related problems). The small prevalence of Glaucoma made the value of creating dependable early detection systems less valuable for the policy-maker [9]. Dependency on human expertise, but at the same time the need to eliminate subjectivity and variability in the diagnosing process also becomes a challenge in the current Glaucoma management system.
Deep learning has a big potential in automating the diagnosing process, eliminating the subjectivity and dependency problems. Using the Hillel Yaffe Glaucoma Dataset (HYGD), the goal of this study is to develop a quality-aware deep learning model for classifying whether a person has a glaucoma, even in the very early stage of the condition by utilizing the Gold Standard annotations through comprehensive OCT and examinations.
Dataset Justification
Research in this project relies on the Hillel-Yaffe Glaucoma Dataset (HYGD), a publicly available dataset on PhysioNet [10], [12]. Designed for glaucoma detection, particularly glaucomatous optic neuropathy (GON), it features 747 high-quality retinal fundus images from 288 patients, with expert labels marking them as glaucomatous (GON+) or non-glaucomatous (GON-) cases [10].
HYGD is a strong fit for this task because fundus images are a standard clinical tool for spotting optic nerve head changes that signal glaucoma [11]. This makes it well-suited for training deep learning models to detect GON. It also includes a quality score (1 to 10) for each image [10], which is ideal for developing quality-aware models.
The dataset stands out for capturing real clinical variation, with patients aged 36-95 years and images of differing quality. This lets us test the model not only on classification accuracy but also on how well it handles suboptimal images, which is common in practice.
Still, HYGD brings challenges like class imbalance (548 GON+ vs. 199 GON- images) and multiple images per patient. These make it realistic but demanding. These challenges are addressed through patient-level splitting and imbalance mitigation strategies, leading to more robust and clinically relevant results.
Deep Learning Methodology
This study employs a deep learning approach using the EfficientNet-B0 architecture for binary classification of glaucoma from retinal fundus images. The model is initialized with pre-trained weights to leverage transfer learning and improved performance on limited medical datasets. The final classification layer is modified to produce a single output neuron, making it suitable for binary classification tasks.
The overall pipeline consists of data preprocessing, feature engineering, and patient-level data splitting. A quality-based feature is introduced to identify low-quality images, and a patient-level consistency check is performed to ensure label reliability. To prevent data leakage, the dataset is split into training (70%), validation (15%), and testing (15%) sets based on patient IDs using stratified sampling. Image preprocessing includes resizing, normalization, and data augmentation techniques such as flipping and rotation to improve model generalization, while class imbalance is addressed using a weighted sampling strategy. 
The model is trained using the AdamW optimizer with Binary Cross-Entropy Loss (BCEWithLogitsLoss), along with a learning rate scheduler and early stopping to ensure stable convergence and prevent overfitting. In addition, this study introduces a Quality-Weighted Inference mechanism, where the final prediction is adjusted based on the image quality score. This approach ensures that predictions from low-quality images are assigned lower confidence or flagged for retake, thereby improving diagnostic reliability and aligning the system with real-world clinical requirements.
Preprocessing Steps
A structured preprocessing pipeline was implemented to maintain data quality, ensure experimental validity, and facilitate reproducibility. The process started with cleaning: irrelevant columns were removed, along with unnecessary metadata. Rows lacking essential information like image name, patient ID, label, quality score, or path were dropped to preserve dataset integrity.
Duplicates were then identified and removed at both the row and image-name levels to avoid redundancy impacting training or evaluation. Labels were converted to a binary format (GON- as 0, GON+ as 1), and data types for patient IDs and quality scores were adjusted for compatibility with later steps.
To address the quality-aware requirements, quality scores were categorized into low, medium, and high groups for subgroup analysis. While the baseline model relied only on images, these preparations enable future enhancements.
Given that multiple images could belong to the same patient, splitting was done at the patient level. Patient-level labels informed a stratified split into training, validation, and test sets (70:15:15 ratio), preserving class balance and preventing leakage–no patient appeared in more than one set.
Fundus images were resized to 224 x 224 pixels to fit EfficientNet-B0 [13]. Training images underwent augmentation with random horizontal flips, small rotations, and color jitter to enhance generalization. Images were subsequently converted to tensors and normalized using ImageNet mean and standard deviation values for stable training.
Class imbalance in training was mitigated using WeightedRandomSampler, which increased sampling of the minority class to minimize bias and promote balanced learning. The overall pipeline is reproducible and complies with the competition’s rules for strict, validated train/validation/test separation.
Results
Training Performance
The training process of the EfficientNet-B0 model demonstrates stable convergence across epochs. The training and validation loss decrease consistently, indicating that the model is able to learn meaningful representations from the data.

Figure 1. Training and validation loss curves of the EfficientNet-B0 model across epochs.
Figure 1 shows that both curves exhibit a downward trend with a relatively small gap between training and validation loss. This suggests that the model generalizes well and does not suffer from significant overfitting.

Classification Performance
To comprehensively evaluate the classification performance, both visual and quantitative metrics are analyzed to assess the model’s ability to distinguish between glaucoma (GON+) and normal (GON−) cases.

Figure 2. Confusion matrix of the EfficientNet-B0 model on the test dataset.
Figure 2 shows that the model correctly classifies 28 normal cases (True GON−) and 91 glaucoma cases (True GON+), with only 1 false positive and 1 false negative. This indicates that the model achieves high accuracy with minimal misclassification and is highly reliable in distinguishing between glaucoma (GON+) and normal (GON−) cases.
Class
Precision
Recall
F1-score
GON−
0.97
0.97
0.97
GON+
0.99
0.99
0.99

In addition, the classification report further confirms the robustness of the model’s performance. For glaucoma cases (GON+),, the model achieves a precision of 0.99, recall of 0.99, and F1-score of 0.99, indicating near-perfect detection with very few missed cases or false alarms. For normal cases (GON−), the model also shows strong performance with balanced precision, recall, and F1-score values of 0.97. The overall accuracy reaches 0.98, confirming that the model performs consistently well across both classes.

ROC Analysis
The Receiver Operating Characteristic (ROC) curve is used to assess the model’s ability to distinguish between glaucoma (GON+) and normal (GON−) cases across different classification thresholds.

Figure 3. ROC Curve of the EfficientNet-B0 model.
Figure 3 shows the ROC curve demonstrates that the EfficientNet-B0 model achieves excellent discriminative performance with an Area Under the Curve (AUC) of 0.9985. The curve indicates that the model maintains a very high true positive rate while keeping the false positive rate extremely low across different classification thresholds. This suggests that the model is highly effective in distinguishing between glaucoma (GON+) and normal (GON−) cases, providing reliable and well-balanced performance suitable for medical screening applications.

Impact of Image Quality
To further analyze the robustness of the model, its performance is evaluated across different image quality levels.


Figure 4. Model performance across different image quality levels (low, medium, high) measured by accuracy, recall, specificity, and F1-score.
Figure 4 shows that the model performance varies across different image quality levels, with higher accuracy and recall achieved on high-quality images compared to low-quality ones. Low-quality images tend to result in more misclassifications, indicating that image clarity plays a significant role in model reliability. This finding highlights the importance of incorporating image quality assessment in medical image analysis, as it can help improve diagnostic safety and guide decision-making, particularly in cases where input data may be suboptimal.
Interpretability
This section explores the internal mechanisms of the model in generating classification decisions between Glaucoma Optic Neuropathy (GON+) and non-glaucomatous (GON-). The focus is placed on transparency, clinical validity, and predictive reliability within the context of image quality.
Model Feature Learning Mechanism
The EfficientNet-B0 model incrementally extracts hierarchical features, progressing from global patterns to local retinal structures. Observations indicate that the learned features predominantly focus on the optic disc and neuroretinal rim—the primary indicators for glaucoma diagnosis. This suggests that the model identifies clinically significant biological structures rather than merely memorizing data patterns.
B.  Model Focus Analysis Using Grad-CAM
To understand the model’s decision-making process, visualisations were conducted using the Grad-CAM method. The results demonstrate that the model consistently focuses its attention on the optic disc area across various types of predictions.

Figure 5. True Positive (GON+) cases

Figure 6. True Negative (GON-)

Figure 7. False Negative
Grad-CAM visualizations reveal that the model consistently prioritizes the optic disc area across all prediction categories. In True Positive (GON+) cases, intense activation aligns with clinical markers such as cup enlargement and neuroretinal rim thinning. Conversely, in True Negative (GON-) cases, the model maintains focus on the optic disc but shows no abnormal activation patterns, demonstrating its ability to distinguish pathological conditions. In False Negative cases, although the focus remains correctly localized, the activation intensity is notably weaker, suggesting that subtle glaucomatous traits may fall below the model’s detection threshold. These findings indicate that errors stem from subtle feature limitations rather than incorrect focus. 

Figure 8. Grad-CAM Visual Interpretability
Exemplifies this via a GON+ fundus image, where activation is predominantly localized within the optic disc and neuroretinal rim. This evidence confirms that the model extracts clinically relevant features rather than mere statistical correlation thereby aligning its decision-making with established medical principles and enhancing overall trustworthiness.
Furthermore, the model’s output probabilities provide a measure of predictive certainty, where lower confidence scores near the decision threshold highlight cases the necessitate further clinical validation by an expert.
C.   Quality-Weighted Inference and Model Consistency
To enhance reliability in real-world scenarios, the system implements a quality-weighted inference mechanism that integrates normalized image quality scores as weighting factors for the predicted probabilities. This generates a weighted confidence level that reflects predictive certainty adjusted for input quality. Consequently, for low-quality images, the system automatically reduces confidence or recommends image re-acquisition to prevent misdiagnosis. As Illustrated in Fig. 9, a low quality fundus image (3.78) results in a low weighted confidence of 0.24, triggering a recommendation for re-acquisition despite the GON+ prediction. Conversely, high-quality images yield stable, reliable estimates suitable for clinical use.

Figure 9. Quality-weighted inference
The model maintains consistent performance across image quality categories, indicating robustness to quality fluctuations. However, the limited number of low-quality samples necessitates cautious interpretation, and further validation with diverse datasets is required to ensure generalization under extreme conditions.
Clinical Impact
The implementation of the quality-aware deep learning framework presents an abundance of opportunities to create a transformative shift in the clinical management of GON, especially in areas where healthcare facilities are still inaccessible.
Improve Sensitivity of the Diagnosing System for Early Diagnosis
The model could overcome the false positive diagnosis by having a quality weighted classification process and eliminating the subjective view in examination. By implementing the system as an initial screening tool, the model could catch the subtle sign of Glaucoma in the optic nerve and identify high-risk individuals, leading to a better and earlier management of the condition to prevent total blindness.
Patient-Oriented Examination System
By utilizing the advancement of deep learning, patients no longer have to do multiple screening in the Visual Field test or tensed OPT, but rather only one DFI and get the diagnosis based on the pattern the model analyzes, making the procedure feels less invasive. This improves the patient’s comfort and enables higher screening throughput in clinical settings with a high diagnostic quality.
Community-Center Care for Continuous Progression Monitoring
Intermittent monitoring to the hospital could tire the patient, physically and financially burdensome especially for people living far from the town where ophthalmologists and experts practice. The implementation of this model in community centers like public clinics made it possible for patients to have a low-effort continuous monitoring, therefore could monitor the progression of Glaucoma more frequently and take actions early if an alarming change is detected, without missing one. This could make the Glaucoma management system more accessible and affordable for everyone, reducing the disparities in the society. 
Bridging the Specialist Gap in Areas
Ophtholmologist and experts are not always available in areas, creating gaps in the detection and quality of diagnosis. The model provides automated risk predictions and is built on clinically reliable annotations that make it possible for patients to get early warning with their primary and local healthcare workers. This ensures that specialist time is prioritized for high-risk patients while minimizing delayed diagnosis, extends the reach of diagnostic capability in areas.
References
[1] W. S. Shalaby, A. G. Shukla, and R. Razeghinejad, "Glaucomatous optic neuropathy," in Optic Neuropathy: From Diagnosis to Treatment, M. Nugent, Ed. New York, NY, USA: Nova Science Publishers, 2020, pp. 1–126.
[2] P. Ramulu, "Glaucoma and disability: which tasks are affected, and at what stage of disease?" Curr. Opin. Ophthalmol., vol. 20, no. 2, pp. 92–98, Mar. 2009, doi: 10.1097/ICU.0b013e32832401a9.
[3] H. Lee, S. N. Kim, H. Y. Kim, and S. K. Sohn, "Illness Experience of Glaucoma Patients," Res. Community Public Health Nurs., vol. 35, no. 1, pp. 99–111, 2024, doi: 10.12799/rcphn.2024.00458.
[4] N. N. Gaibullaeva, "The role of clinical examination early diagnosis of glaucoma," Int. J. Health Med. Sci., vol. 4, no. 3, pp. 333–337, Sep. 2021, doi: 10.31295/ijhms.v4n3.1745.
[5] Z. Soh et al., "The Global Extent of Undetected Glaucoma in Adults: A Systematic Review and Meta-analysis," Ophthalmology, vol. 128, no. 10, pp. 1393–1404, Oct. 2021, doi: 10.1016/j.ophtha.2021.04.009.
[6] S. Thapa, I. Paudyal, P. Joshi, K. Singh, and A. Parajuli, "Glaucoma in Developing Countries," Nepalese J. Ophthalmol., vol. 13, no. 1, pp. 112–121, Jan. 2021, doi: 10.3126/nepjoph.v13i1.35606.
[7] C. Jan, M. He, A. Vingrys, Z. Zhu, and R. S. Stafford, "Diagnosing glaucoma in primary eye care and the role of Artificial Intelligence applications for reducing the prevalence of undetected glaucoma in Australia," Eye, vol. 38, no. 11, pp. 2003–2013, Aug. 2024, doi: 10.1038/s41433-024-03026-z.
[8] Z. Abdul Basith and M. Ibrahim, "Comprehensive overview of Challenges in Diagnosing and Monitoring Glaucoma Present ongoing Complexities," in Proc. 4th Int. Conf. Recent Adv. Comput. Commun. (ICRACC), Chennai, India, Jan. 2024.
[9] M. Cordeiro, C. Birt, J. Dias, and A. Tatham, "Challenges and Unmet Needs in the Diagnosis and Management of Glaucoma: Recommendations for Future Research and Practice," Curr. Ophthalmol. Rep., vol. 14, 2026, doi: 10.1007/s40135-025-00344-7.
[10]  O. Abramovich, H. Pizem, J. Fhima, E. Berkowitz, B. Gofrit, J. Van Eijgen, E. Blumenthal, and J. Behar, “Hillel Yaffe Glaucoma Dataset (HYGD): A gold-standard annotated fundus dataset for glaucoma detection,” PhysioNet, version 1.0.0, 2025.
[11] R. N. Weinreb, T. Aung, and F. A. Medeiros, “The pathophysiology and treatment of glaucoma: a review,” Journal of the American Medical Association (JAMA), vol. 311, no. 18, pp. 1901–1911, 2014.
[12] A. L. Goldberger et al., “PhysioBank, PhysioToolkit, and PhysioNet: Components of a new research resource for complex physiologic signals,” Circulation, vol. 101, no. 23, pp. e215–e220, 2000.
[13] M. Tan and Q. Le, “EfficientNet: Rethinking Model Scaling for Convolutional Neural Networks,” in Proceedings of the International Conference on Machine Learning (ICML), 2019.
