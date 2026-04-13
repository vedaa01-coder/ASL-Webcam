import torch, torchvision as tv
model = tv.models.mobilenet_v3_small(num_classes=29)
model.load_state_dict(torch.load("asl_mobilenet.pth", map_location="cpu"))
model.eval()
dummy = torch.randn(1,3,64,64)
torch.onnx.export(model, dummy, "asl_mobilenet.onnx",
                  input_names=["input"], output_names=["logits"],
                  opset_version=12)