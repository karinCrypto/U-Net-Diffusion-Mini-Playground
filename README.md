https://wikidocs.net/275453 > 이 독스 정리하기에 되게 좋음 

https://www.emergentmind.com/topics/hardware-lottery
https://www.mdpi.com/2504-4990/5/2/24
https://research.kuleuven.be/portal/en/project/3E230402
U-Net Diffusion Mini Playground

FashionMNIST로 시작하는 이미지 생성 입문 프로젝트

이 레포는 “U-Net으로 노이즈 제거하면… 혹시 이미지도 만들 수 있지 않을까?”라는 아주 귀여운 호기심에서 출발해요.
원래 의학 영상 분할용으로 설계된 U-Net을, 디퓨전 모델의 tiny baby 버전처럼 활용해보는 흐름이에요.

FashionMNIST처럼 작고 심플한 이미지에서 시작해서,
Denoising → Generation까지 이어지는 전체 파이프라인을 직접 구현해볼 수 있어요.

1. 프로젝트 개요

이 노트북에서는 아래 과정을 순서대로 경험합니다.

FashionMNIST 데이터 불러오기 & 전처리

ToTensor, Resize, HorizontalFlip

이미지 스케일 [-1, 1] 정규화

U-Net 구조 구현

DownBlock (Conv → BN → ReLU → Conv → BN → ReLU → MaxPool)

UpBlock (ConvTranspose2d 기반 업샘플링 + Skip Connection)

전체 U-Net 모델 결합

노이즈 추가 & 제거 학습

임의의 가우시안 노이즈 주입

MSE 기반 denoising 학습

순수한 노이즈 → 이미지 생성 시도

결과는… 약간 잉크 번짐 같지만, 발전 가능성 충분!

2. 데이터셋

FashionMNIST(28×28 → 16×16으로 리사이즈).
Torchvision에서 자동 다운로드되며,
간단한 augmentation과 함께 [-1, 1] 스케일로 변환됩니다.

transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.RandomHorizontalFlip(),
    transforms.Lambda(lambda t: (t * 2) - 1),
])

3. U-Net 아키텍처 설명
DownBlock

두 번의 Conv-BN-ReLU 후 MaxPool로 다운샘플링.

UpBlock

ConvTranspose2d로 업샘플링하고, 대응되는 DownBlock 출력을 skip connection으로 concat.

전체 U-Net 구조

down0 → down1 → down2

latent embedding

up0 → up1 → up2

최종 Conv로 1채널 이미지 복구

모델 파라미터 수는 대략 ~150K 수준으로 가볍습니다.

4. 노이즈 주입
percent = 0.5
noisy = alpha * imgs + beta * noise


여기서 alpha, beta는 각각 원본/노이즈 비율이에요.
학습 과정에서 모델이 얼마나 공격적으로 노이즈를 지워내는지 판단할 수 있어요.

5. 손실 함수 (Denoising)

원본 이미지와 모델이 복원한 이미지의 MSE 차이를 최소화합니다.

6. 학습

Adam(1e-4), 배치 128.
학습 중 샘플을 출력하여 Original / Noisy / Predicted 비교.

7. 노이즈에서 이미지 생성

훈련 종료 후 순수 랜덤 노이즈만 넣어서 model(noise)를 출력합니다.
아직까지는 의류라기보다 잉크 얼룩과 데칼코마니 같은 형태가 보이지만,
Diffusion Steps / Time Embedding / U-Net 깊이 추가하면
점차 “진짜 생성 모델”에 가까워져요.

8. 다음 단계

이 레포는 "Diffusion의 맛보기"에 해당해요.
다음 단계에서는 아래를 붙여보면 좋습니다.

timestep embedding 추가

DDPM forward/backward process

classifier-free guidance

U-Net 깊이 확장

residual block + attention 추가

9. 실행
pip install torch torchvision matplotlib
jupyter notebook

10. 구조
📂 diffusion-unet-fashionmnist
 ├── unet_diffusion.ipynb
 ├── README.md  ← 지금 이거
 └── /data (자동 다운로드)

11. License

MIT License
