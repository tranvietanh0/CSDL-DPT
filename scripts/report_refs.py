"""Danh muc tai lieu tham khao cua Bao cao 1 (build_report1.py, build_docs.py).

REFERENCES: [(khoa, noi dung)] theo dung thu tu danh so [1], [2], ... trong bao cao.
REF[khoa] -> so thu tu (chuoi), dung khi trich dan trong van ban: f"... [{REF['swain']}]".
"""
from __future__ import annotations

REFERENCES: list[tuple[str, str]] = [
    ('slides',
     'Bài giảng học phần Hệ cơ sở dữ liệu đa phương tiện (các bài 1, 2, 6, 7, 8, 11), Khoa Công nghệ Thông tin, Học viện Công nghệ Bưu chính Viễn thông.'),
    ('commons',
     'Wikimedia Commons – kho tư liệu đa phương tiện mở, https://commons.wikimedia.org; MediaWiki Action API, https://www.mediawiki.org/wiki/API:Main_page. Tác giả và giấy phép của từng ảnh được lưu trong siêu dữ liệu (data/manifest.csv).'),
    ('segformer',
     'E. Xie, W. Wang, Z. Yu, A. Anandkumar, J. M. Alvarez, P. Luo, “SegFormer: Simple and Efficient Design for Semantic Segmentation with Transformers,” Advances in Neural Information Processing Systems (NeurIPS), 2021.'),
    ('ade20k',
     'B. Zhou, H. Zhao, X. Puig, S. Fidler, A. Barriuso, A. Torralba, “Scene Parsing through ADE20K Dataset,” Proc. IEEE Conference on Computer Vision and Pattern Recognition (CVPR), 2017.'),
    ('grabcut',
     'C. Rother, V. Kolmogorov, A. Blake, “GrabCut: Interactive Foreground Extraction using Iterated Graph Cuts,” ACM Transactions on Graphics, vol. 23, no. 3, pp. 309–314, 2004.'),
    ('mobilenet',
     'M. Sandler, A. Howard, M. Zhu, A. Zhmoginov, L.-C. Chen, “MobileNetV2: Inverted Residuals and Linear Bottlenecks,” Proc. IEEE Conference on Computer Vision and Pattern Recognition (CVPR), 2018.'),
    ('imagenet',
     'J. Deng, W. Dong, R. Socher, L.-J. Li, K. Li, L. Fei-Fei, “ImageNet: A Large-Scale Hierarchical Image Database,” Proc. IEEE Conference on Computer Vision and Pattern Recognition (CVPR), 2009.'),
    ('onnx',
     'ONNX Runtime, https://onnxruntime.ai; mô hình dùng trong hệ thống: SegFormer-b0 ADE20K bản ONNX (Hugging Face, Xenova/segformer-b0-finetuned-ade-512-512) và MobileNetV2-12 (ONNX Model Zoo).'),
    ('swain',
     'M. J. Swain, D. H. Ballard, “Color Indexing,” International Journal of Computer Vision, vol. 7, no. 1, pp. 11–32, 1991.'),
    ('stricker',
     'M. Stricker, M. Orengo, “Similarity of Color Images,” Proc. SPIE 2420, Storage and Retrieval for Image and Video Databases III, pp. 381–392, 1995.'),
    ('pwh',
     'G. Lu, J. Phillips, “Using Perceptually Weighted Histograms for Colour-based Image Retrieval,” Proc. Fourth International Conference on Signal Processing (ICSP), 1998.'),
    ('glcm',
     'R. M. Haralick, K. Shanmugam, I. Dinstein, “Textural Features for Image Classification,” IEEE Transactions on Systems, Man, and Cybernetics, vol. SMC-3, no. 6, pp. 610–621, 1973.'),
    ('lbp',
     'T. Ojala, M. Pietikäinen, T. Mäenpää, “Multiresolution Gray-Scale and Rotation Invariant Texture Classification with Local Binary Patterns,” IEEE Transactions on Pattern Analysis and Machine Intelligence, vol. 24, no. 7, pp. 971–987, 2002.'),
    ('tamura',
     'H. Tamura, S. Mori, T. Yamawaki, “Textural Features Corresponding to Visual Perception,” IEEE Transactions on Systems, Man, and Cybernetics, vol. 8, no. 6, pp. 460–473, 1978.'),
    ('hu',
     'M.-K. Hu, “Visual Pattern Recognition by Moment Invariants,” IRE Transactions on Information Theory, vol. 8, no. 2, pp. 179–187, 1962.'),
    ('fourier',
     'C. T. Zahn, R. Z. Roskies, “Fourier Descriptors for Plane Closed Curves,” IEEE Transactions on Computers, vol. C-21, no. 3, pp. 269–281, 1972.'),
    ('dct',
     'N. Ahmed, T. Natarajan, K. R. Rao, “Discrete Cosine Transform,” IEEE Transactions on Computers, vol. C-23, no. 1, pp. 90–93, 1974.'),
    ('jpeg',
     'G. K. Wallace, “The JPEG Still Picture Compression Standard,” IEEE Transactions on Consumer Electronics, vol. 38, no. 1, pp. xviii–xxxiv, 1992.'),
    ('phash',
     'C. Zauner, “Implementation and Benchmarking of Perceptual Image Hash Functions,” Master’s thesis, Upper Austria University of Applied Sciences, Hagenberg, 2010.'),
    ('fisher',
     'R. A. Fisher, “The Use of Multiple Measurements in Taxonomic Problems,” Annals of Eugenics, vol. 7, no. 2, pp. 179–188, 1936.'),
    ('knn',
     'T. Cover, P. Hart, “Nearest Neighbor Pattern Classification,” IEEE Transactions on Information Theory, vol. 13, no. 1, pp. 21–27, 1967.'),
]

REF: dict[str, str] = {k: str(i) for i, (k, _) in enumerate(REFERENCES, 1)}
