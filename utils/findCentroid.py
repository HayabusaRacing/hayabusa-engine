import argparse
from stl import mesh

def main():
    parser = argparse.ArgumentParser(description='Calculate center of STL mesh.')
    parser.add_argument('file', help='Path to the STL file')
    args = parser.parse_args()

    your_mesh = mesh.Mesh.from_file(args.file)
    center = your_mesh.points.mean(axis=0).reshape(-1, 3).mean(axis=0)
    print(f"Center of the mesh: {center}")

if __name__ == "__main__":
    main()
