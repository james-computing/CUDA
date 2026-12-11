# Without sudo, would just use ncu.
# sudo resets the PATH, then $(which ncu) finds the ncu command. 
sudo $(which ncu) --set full -o profile -f ./build/app