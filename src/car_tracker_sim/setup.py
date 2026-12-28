from glob import glob
import os
from setuptools import find_packages, setup

package_name = 'car_tracker_sim'


def collect_data_files(src_dir, dst_prefix):
    entries = []
    for root, _, files in os.walk(src_dir):
        if not files:
            continue
        rel = os.path.relpath(root, src_dir)
        dst = os.path.join('share', package_name, dst_prefix) if rel == '.' else os.path.join(
            'share', package_name, dst_prefix, rel
        )
        entries.append((dst, [os.path.join(root, f) for f in files]))
    return entries


data_files = [
    ('share/ament_index/resource_index/packages', ['resource/' + package_name]),
    ('share/' + package_name, ['package.xml']),
    ('share/' + package_name + '/launch', glob('launch/*.py')),
]
data_files += collect_data_files('worlds', 'worlds')
data_files += collect_data_files('models', 'models')

setup(
    name=package_name,
    version='0.0.0',
    packages=find_packages(exclude=['test']),
    data_files=data_files,
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='ubuntu',
    maintainer_email='ubuntu@example.com',
    description='Gazebo Sim arena world, rc_car/dummy models, and launch files matching maps/map.yaml',
    license='Apache-2.0',
)
