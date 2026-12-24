from setuptools import find_packages, setup

package_name = 'webcam_pubsub'

setup(
    name=package_name,
    version='0.0.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='ubuntu',
    maintainer_email='ubuntu@example.com',
    description='ROS2 Exercise 1 package with webcam image and data publishers/subscribers',
    license='Apache-2.0',
    extras_require={
        'test': [
            'pytest',
        ],
    },
    entry_points={
        'console_scripts': [
            '2_0_a_image_publisher = webcam_pubsub.2_0_a_image_publisher:main',
            '2_0_b_image_subscriber = webcam_pubsub.2_0_b_image_subscriber:main',
            '2_0_c_data_publisher = webcam_pubsub.2_0_c_data_publisher:main',
            '2_0_d_data_subscriber = webcam_pubsub.2_0_d_data_subscriber:main',
        ],
    },
)
