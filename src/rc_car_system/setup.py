from glob import glob

from setuptools import find_packages, setup

package_name = 'rc_car_system'

setup(
    name=package_name,
    version='0.0.0',
    packages=find_packages(exclude=['test']),
    package_data={package_name: ['*.pt']},
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        ('share/' + package_name + '/launch', glob('launch/*.launch.py')),
        ('share/' + package_name + '/config', glob('config/*')),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='ubuntu',
    maintainer_email='ubuntu@example.com',
    description='RC car tracking AMR: vision, localization and control nodes + launch',
    license='Apache-2.0',
    extras_require={
        'test': [
            'pytest',
        ],
    },
    entry_points={
        'console_scripts': [
            'webcam_vision_node = rc_car_system.webcam_vision_node:main',
            'map_webcam_sync_node = rc_car_system.map_webcam_sync_node:main',
            'amr_controller_node = rc_car_system.amr_controller_node:main',
            'calibrate_homography = rc_car_system.calibrate_homography:main',
            'nav_activate = rc_car_system.nav_activate:main',
            'calibrate_lens = rc_car_system.calibrate_lens:main',
            'map_view = rc_car_system.map_view:main',
            'webcam_view = rc_car_system.webcam_view:main',
            'auto_calibrate = rc_car_system.auto_calibrate:main',
        ],
    },
)
