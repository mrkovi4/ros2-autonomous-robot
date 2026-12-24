import os
from glob import glob

from setuptools import find_packages, setup

package_name = 'my_robot'

setup(
    name=package_name,
    version='1.0.0',
    # only the my_robot/ package is installed; sim/, autostart/ and tools/ are not
    packages=find_packages(exclude=['test', 'sim', 'autostart']),
    package_data={package_name: ['vision_page.html']},  # web UI page for vision.py
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        (os.path.join('share', package_name, 'launch'), glob('launch/*.py')),
        (os.path.join('share', package_name, 'config'), glob('config/*.yaml')),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='Mark',
    maintainer_email='markshred01@gmail.com',
    description='Autonomous Studica VMX tank robot: coverage, teach-and-repeat, gripper, camera',
    license='MIT',
    extras_require={'test': ['pytest']},
    # nodes started with `ros2 run my_robot <name>`
    entry_points={
        'console_scripts': [
            # driving
            'diff_drive = my_robot.diff_drive:main',
            'joy_to_twist = my_robot.joy_to_twist:main',
            'joy_check = my_robot.joy_check:main',
            # navigation
            'odom = my_robot.odom:main',
            'scan_filter = my_robot.scan_filter:main',
            'scan_check = my_robot.scan_check:main',
            'cover_all = my_robot.cover_all:main',
            'explore = my_robot.explore:main',
            # gripper
            'gripper = my_robot.gripper:main',
            'joy_gripper = my_robot.joy_gripper:main',
            'servo_setup = my_robot.servo_setup:main',
            # camera
            'vision = my_robot.vision:main',
            # teach and repeat
            'teach = my_robot.teach:main',
            'start_check = my_robot.start_check:main',
            'mission = my_robot.mission:main',
        ],
    },
)
