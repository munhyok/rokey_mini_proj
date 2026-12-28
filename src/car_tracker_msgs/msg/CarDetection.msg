std_msgs/Header header
bool detected
string class_name
int32 track_id
float32 confidence

# Bounding box in original image pixels
float32 x1
float32 y1
float32 x2
float32 y2
float32 img_width
float32 img_height

# Normalized horizontal offset (-1.0 left ~ +1.0 right) and depth
float32 err_x
float32 depth_m
geometry_msgs/Point position_cam
