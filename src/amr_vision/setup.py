from glob import glob
from setuptools import find_packages, setup

package_name = 'amr_vision'

setup(
    name=package_name,
    version='0.1.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        ('share/' + package_name + '/weights', glob('weights/*.pt')),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='hv-04',
    maintainer_email='hv-04@todo.todo',
    description='OAK-D RGB+Depth synchronized YOLO detection and 3D projection node.',
    license='MIT',
    tests_require=['pytest'],
    entry_points={
        'console_scripts': [
            'amr_vision_node = amr_vision.amr_vision_node:main',
        ],
    },
)
