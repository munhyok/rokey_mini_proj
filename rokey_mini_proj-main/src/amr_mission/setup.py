from glob import glob
import os
from setuptools import find_packages, setup

package_name = 'solo_amr_mission'

setup(
    name=package_name,
    version='0.1.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        (os.path.join('share', package_name, 'launch'), glob('launch/*.launch.py')),
        (os.path.join('share', package_name, 'config'), glob('config/*.yaml')),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='jtw',
    maintainer_email='jtw@example.com',
    description='Solo end-to-end TurtleBot4 mission state machine, controller, and offline simulator.',
    license='Apache-2.0',
    tests_require=['pytest'],
    entry_points={
        'console_scripts': [
            'mission_manager_node = solo_amr_mission.mission_manager_node:main',
            'amr_controller_node = solo_amr_mission.amr_controller_node:main',
            'sim_environment_node = solo_amr_mission.sim_environment_node:main',
        ],
    },
)
