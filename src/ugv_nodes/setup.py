from setuptools import find_packages, setup

package_name = 'ugv_nodes'

setup(
    name=package_name,
    version='0.0.1',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='Vasudev Agarwal',
    maintainer_email='vasu14devagarwal@gmail.com',
    description='Python nodes for the UGV project',
    license='TODO: License declaration',
    entry_points={
        'console_scripts': [
            # <command name> = <python module>:<function>
            'teleop_arrows = ugv_nodes.teleop_arrows:main',
            'dataset_logger = ugv_nodes.dataset_logger:main',
            'vla_navigator = ugv_nodes.vla_navigator:main',
            'event_visualizer = ugv_nodes.event_visualizer:main',
        ],
    },
)
