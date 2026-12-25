from glob import glob
import os
from setuptools import find_packages, setup

package_name = 'amr_vision'

setup(
    name=package_name,
    version='0.1.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        (os.path.join('share', package_name, 'launch'), glob('launch/*.launch.py')),
        (os.path.join('share', package_name, 'config'), glob('config/*.yaml')),
        (os.path.join('share', package_name, 'weights'), glob('weights/*.pt')),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='munhyok',
    maintainer_email='munhyok@example.com',
    description='OAK-D RGB+Depth synchronized YOLO detection and 3D target localization for TurtleBot4 AMR.',
    license='Apache-2.0',
    tests_require=['pytest'],
    entry_points={
        'console_scripts': [
            'amr_vision_node = amr_vision.amr_vision_node:main',
        ],
    },
)
