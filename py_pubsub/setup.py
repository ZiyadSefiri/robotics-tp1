from setuptools import find_packages, setup

package_name = 'py_pubsub'

setup(
    name=package_name,
    version='0.1.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        # Register the package with ament index
        ('share/ament_index/resource_index/packages', ['resource/' + package_name]),
        # Install package.xml
        ('share/' + package_name, ['package.xml']),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='Ziyad',
    maintainer_email='ziyad@todo.todo',
    description='Hand gesture control for turtlesim using a CNN',
    license='MIT',
    tests_require=['pytest'],
    entry_points={
        'console_scripts': [
            # ---------------------------------------------------------------
            # This registers the node so you can launch it with:
            #   ros2 run py_pubsub turtle_gesture_controller
            #
            # Format: '<executable_name> = <package>.<module>:<function>'
            # ---------------------------------------------------------------
            'turtle_gesture_controller = py_pubsub.turtle_gesture_controller:main',
        ],
    },
)
