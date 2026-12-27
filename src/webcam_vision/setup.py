from glob import glob

from setuptools import find_packages, setup

package_name = 'webcam_vision'

setup(
    name=package_name,
    version='0.1.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        # 모델과 보정 값도 함께 설치한다 (webcam_vision/paths.py가 찾는다)
        ('share/' + package_name + '/weights', glob('weights/*.pt')),
        ('share/' + package_name + '/calibration', glob('calibration/*.json')),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='djshs20171416',
    maintainer_email='djshs20171416@users.noreply.github.com',
    description='Fixed webcam YOLO detection of the RC car: '
                '2D boxes, detection state and map point',
    license='Apache-2.0',
    extras_require={
        'test': [
            'pytest',
        ],
    },
    entry_points={
        'console_scripts': [
            'webcam_vision_node = webcam_vision.webcam_vision_node:main',
            'calibrate_webcam_map = webcam_vision.calibrate_webcam_map:main',
        ],
    },
)
