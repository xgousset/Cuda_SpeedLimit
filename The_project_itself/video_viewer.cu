#include <jetson-utils/videoSource.h>
#include <jetson-utils/videoOutput.h>
#include <jetson-utils/cudaColorspace.h>
#include <jetson-utils/cudaMappedMemory.h>
#include <jetson-utils/imageIO.h>
#include <jetson-utils/cudaResize.h>
#include <cuda_runtime.h>
#include <jetson-utils/cudaFont.h>
#include <jetson-utils/cudaMath.h>

#include <opencv2/highgui.hpp>
#include <opencv2/cudaimgproc.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

#include <cstdlib>
#include <cstdio>
#include <iostream>
#include <chrono>
#include <climits>
#include <algorithm>
#include <vector>

__device__ bool circle = false;

__device__ int minx = INT_MAX;  //left of circle
__device__ int miny = INT_MAX;  //top of circle
__device__ int maxx = -1;       //right of circle
__device__ int maxy = -1;       //bottom of circle
__device__ bool squareDrawn = false;

__device__ int nbRed = 0;
__device__ unsigned int finishedThreads = 0;

using namespace std;
const int BLOCK_SIZE_X = 16;
const int BLOCK_SIZE_Y = 16;
constexpr int SPEED_CLASS_COUNT = 7;
constexpr int TEMPLATE_SIZE = 256;
const int SPEED_VALUES[SPEED_CLASS_COUNT] = {30, 50, 70, 80, 90, 110, 130};


__device__ __forceinline__ bool isRed(const uchar3& p){
	//checks if the pixel p is red or not in IMAGE_RGB8
	unsigned char R = p.x ;
	unsigned char G = p.y ;
	unsigned char B = p.z ;

	return (R>195)&&(R>G+30)&&(R>B+50);
	//return (R>195);
}


//  CUDA Kernel for demo
__global__ void dummyKernel(uchar3* inputFrame, int width, int height) {

    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y; //We need this in order to find where we are located on our screen
    if (x >= width || y >= height)
        return;

    unsigned int totalPixels = (unsigned int)(width*height);
    

    int idx = y*width+x;
    uchar3 pixel = inputFrame[idx];
	//pixel.y = 0;
	//pixel.z = 0;

 	if (isRed(pixel)){ //
		atomicAdd(&nbRed,1);
		atomicMin(&minx,x);
		atomicMin(&miny,y);
		atomicMax(&maxx,x);
		atomicMax(&maxy,y);
	}

	// Ensure all atomic updates are visible before checking circle shape
	__threadfence();
	unsigned int done = atomicAdd(&finishedThreads, 1U) + 1U;
	if (done == totalPixels) {
		int w = maxx - minx + 1;
		int h = maxy - miny + 1;

		if (maxx > minx && maxy > miny && w > 15 && h > 15) {
			float ratio = (float)w / (float)h;

			if (ratio < 1.4f && ratio > 0.65f) {
				circle = true;
			}
		}
	}
}

__global__ void draw_bounding_box(
	uchar3* img, int width, int height,
	int minx, int miny, int maxx, int maxy,
	bool circle
) {
	if (!circle) return;
	if (minx > maxx || miny > maxy) return;
	int x = blockIdx.x * blockDim.x + threadIdx.x;
	int y = blockIdx.y * blockDim.y + threadIdx.y;
	if (x >= width || y >= height) return;

	// Clamp bounding box coordinates around the detected red circle to image bounds
	int x0 = max(0, minx);
	int y0 = max(0, miny);
	int x1 = min(width - 1, maxx);
	int y1 = min(height - 1, maxy);
	if (x0 > x1 || y0 > y1) return;

	uchar3 boxColor = make_uchar3(0, 255, 0); //Green bounding box in RGB
	int idx = y * width + x;

	//topline
	if (y == y0 && x >= x0 && x <= x1)
		img[idx] = boxColor;

	//bottomline
	if (y == y1 && x >= x0 && x <= x1)
		img[idx] = boxColor;

	//leftcolumn
	if (x == x0 && y >= y0 && y <= y1)
		img[idx] = boxColor;

	//rightcolumn
	if (x == x1 && y >= y0 && y <= y1)
		img[idx] = boxColor;
}

// Match the black digits inside the detected red-sign box against each reference.
// The template is resampled to the detected box dimensions, so width/height
// changes (including mild perspective distortion) are accounted for on the GPU.
__global__ void compare_sign_templates(
	const uchar3* frame, int frameWidth,
	int boxX, int boxY, int boxWidth, int boxHeight,
	const unsigned char* templates, unsigned int* counts
) {
	int x = blockIdx.x * blockDim.x + threadIdx.x;
	int y = blockIdx.y * blockDim.y + threadIdx.y;
	int classIndex = blockIdx.z;
	__shared__ unsigned int localCounts[3];
	if (threadIdx.x == 0 && threadIdx.y == 0) {
		localCounts[0] = 0;
		localCounts[1] = 0;
		localCounts[2] = 0;
	}
	__syncthreads();

	if (x < boxWidth && y < boxHeight && classIndex < SPEED_CLASS_COUNT) {
		int templateX = x * TEMPLATE_SIZE / boxWidth;
		int templateY = y * TEMPLATE_SIZE / boxHeight;
		const unsigned char reference = templates[
			classIndex * TEMPLATE_SIZE * TEMPLATE_SIZE + templateY * TEMPLATE_SIZE + templateX];
		uchar3 pixel = frame[(boxY + y) * frameWidth + boxX + x];
		bool liveBlack = pixel.x < 80 && pixel.y < 80 && pixel.z < 80;

		if (liveBlack) atomicAdd(&localCounts[1], 1U);
		if (reference) atomicAdd(&localCounts[2], 1U);
		if (liveBlack && reference) atomicAdd(&localCounts[0], 1U);
	}
	__syncthreads();
	if (threadIdx.x == 0 && threadIdx.y == 0) {
		unsigned int* classCounts = counts + classIndex * 3;
		atomicAdd(&classCounts[0], localCounts[0]);
		atomicAdd(&classCounts[1], localCounts[1]);
		atomicAdd(&classCounts[2], localCounts[2]);
	}
}

bool loadSpeedTemplates(unsigned char** deviceTemplates) {
	std::vector<unsigned char> packed(
		SPEED_CLASS_COUNT * TEMPLATE_SIZE * TEMPLATE_SIZE, 0);
	for (int i = 0; i < SPEED_CLASS_COUNT; ++i) {
		char path[160];
		sprintf(path, "speed_limit_signs/%d/speed_limit_%d.png", SPEED_VALUES[i], SPEED_VALUES[i]);
		cv::Mat image = cv::imread(path, cv::IMREAD_COLOR);
		if (image.empty()) {
			std::cerr << "Impossible de charger l'image de reference : " << path << std::endl;
			return false;
		}

		int minX = image.cols, minY = image.rows, maxX = -1, maxY = -1;
		for (int y = 0; y < image.rows; ++y) {
			const cv::Vec3b* row = image.ptr<cv::Vec3b>(y);
			for (int x = 0; x < image.cols; ++x) {
				const int b = row[x][0], g = row[x][1], r = row[x][2];
				if (r > 195 && r > g + 30 && r > b + 50) {
					minX = std::min(minX, x); minY = std::min(minY, y);
					maxX = std::max(maxX, x); maxY = std::max(maxY, y);
				}
			}
		}
		if (maxX < minX || maxY < minY) {
			std::cerr << "Aucun panneau rouge dans l'image de reference : " << path << std::endl;
			return false;
		}

		cv::Mat sign = image(cv::Rect(minX, minY, maxX - minX + 1, maxY - minY + 1));
		cv::Mat normalized;
		cv::resize(sign, normalized, cv::Size(TEMPLATE_SIZE, TEMPLATE_SIZE),
			0, 0, cv::INTER_AREA);
		unsigned char* destination = packed.data() + i * TEMPLATE_SIZE * TEMPLATE_SIZE;
		for (int y = 0; y < TEMPLATE_SIZE; ++y) {
			const cv::Vec3b* row = normalized.ptr<cv::Vec3b>(y);
			for (int x = 0; x < TEMPLATE_SIZE; ++x) {
				// Store the reference's black-pixel mask; pixel matching and scoring run on CUDA.
				destination[y * TEMPLATE_SIZE + x] =
					(row[x][0] < 80 && row[x][1] < 80 && row[x][2] < 80) ? 1 : 0;
			}
		}
	}

	if (cudaMalloc(reinterpret_cast<void**>(deviceTemplates), packed.size()) != cudaSuccess)
		return false;
	if (cudaMemcpy(*deviceTemplates, packed.data(), packed.size(), cudaMemcpyHostToDevice) != cudaSuccess) {
		cudaFree(*deviceTemplates);
		*deviceTemplates = NULL;
		return false;
	}
	return true;
}


int main(int argc, char** argv) {
	// Keep diagnostics visible as the video loop runs, even when stdout is redirected.
	setvbuf(stdout, NULL, _IOLBF, 0);

    // Create input/output streams
    videoSource* input = videoSource::Create(argc, argv, ARG_POSITION(0));
    videoOutput* output = videoOutput::Create(argv[2], argc, argv);

    if (!input)
        return 0;

    // Pointers for various image buffers
    uchar3* imgCur = NULL;          // Current frame in RGB
    uchar3* imgSmall = NULL;        // Downscaled frame in RGB
    
    
    //double fpsCount =0.0;

    // Get input dimensions and calculate output dimensions
    int inputWidth = input->GetWidth();
    int inputHeight = input->GetHeight();
    int outputWidth = inputWidth * 0.5f;
    int outputHeight = inputHeight * 0.5f;

    // Allocate memory for the images using CUDA Mapped Memory
    if (!cudaAllocMapped(&imgSmall, outputWidth, outputHeight))
        return false;
    
    // Configure the CUDA grid and block dimensions
    dim3 BS(BLOCK_SIZE_X, BLOCK_SIZE_Y);
    dim3 blocks((outputWidth + BS.x - 1) / BS.x, (outputHeight + BS.y - 1) / BS.y);

    // Load a font for overlay text
    cudaFont* font = cudaFont::Create();
    if (!font) {
        LogError("failed to load font for overlay\n");
        return 1;
    }

	char str[256];
    int frameCount = 0; // Count the number of processed frames
	unsigned char* deviceTemplates = NULL;
	unsigned int* deviceMatchCounts = NULL;
	if (!loadSpeedTemplates(&deviceTemplates)) {
		LogError("failed to load speed limit sign templates\n");
		return 1;
	}
	if (cudaMalloc(reinterpret_cast<void**>(&deviceMatchCounts),
		SPEED_CLASS_COUNT * 3 * sizeof(unsigned int)) != cudaSuccess) {
		cudaFree(deviceTemplates);
		LogError("failed to allocate sign comparison counters\n");
		return 1;
	}
	int recognizedSpeed = -1;
	float recognizedScore = 0.0f;
	int pendingSpeed = -1;
	int pendingFrames = 0;

    // Main processing loop
    while (true) {
        int status = 0;

        // Capture a new frame
        if (!input->Capture(reinterpret_cast<void**>(&imgCur), IMAGE_RGB8, 1000, &status)) {
            if (status == videoSource::TIMEOUT)
                continue; // Continue if there's a timeout
            break;        // Stop on end-of-stream or error
        }

		std::chrono::system_clock::time_point startTime = std::chrono::system_clock::now(); 


        // Downscale the current frame and convert to grayscale
        if (CUDA_FAILED(cudaResize(imgCur, inputWidth, inputHeight, imgSmall, outputWidth, outputHeight)))
            return false;

        // Reset device detection variables each frame
        int initMin = INT_MAX;
        int initMax = -1;
        int initZero = 0;
        unsigned int initUZero = 0;
        bool initBool = false;
        cudaMemcpyToSymbol(minx, &initMin, sizeof(int));
        cudaMemcpyToSymbol(miny, &initMin, sizeof(int));
        cudaMemcpyToSymbol(maxx, &initMax, sizeof(int));
        cudaMemcpyToSymbol(maxy, &initMax, sizeof(int));
        cudaMemcpyToSymbol(nbRed, &initZero, sizeof(int));
        cudaMemcpyToSymbol(finishedThreads, &initUZero, sizeof(unsigned int));
        cudaMemcpyToSymbol(circle, &initBool, sizeof(bool));

        // kernel call
        dummyKernel<<<blocks, BS>>>(imgSmall, outputWidth, outputHeight);
        cudaDeviceSynchronize();

        // Copy device bounding box state to host before drawing
        int h_minx = 0, h_miny = 0, h_maxx = 0, h_maxy = 0, h_nbRed = 0;
        bool h_circle = false;
        cudaMemcpyFromSymbol(&h_minx, minx, sizeof(int));
        cudaMemcpyFromSymbol(&h_miny, miny, sizeof(int));
        cudaMemcpyFromSymbol(&h_maxx, maxx, sizeof(int));
        cudaMemcpyFromSymbol(&h_maxy, maxy, sizeof(int));
        cudaMemcpyFromSymbol(&h_nbRed, nbRed, sizeof(int));
        cudaMemcpyFromSymbol(&h_circle, circle, sizeof(bool));

		// Compare the detected sign's black pixels on the GPU. The per-class Dice
		// score is the percentage overlap between the live and reference digit masks.
		if (h_circle && h_minx >= 0 && h_miny >= 0 &&
			h_maxx < outputWidth && h_maxy < outputHeight &&
			h_maxx >= h_minx && h_maxy >= h_miny) {
			int boxWidth = h_maxx - h_minx + 1;
			int boxHeight = h_maxy - h_miny + 1;
			unsigned int zeroCounts[SPEED_CLASS_COUNT * 3] = {};
			cudaMemset(deviceMatchCounts, 0, sizeof(zeroCounts));
			dim3 matchBlocks((boxWidth + BLOCK_SIZE_X - 1) / BLOCK_SIZE_X,
				(boxHeight + BLOCK_SIZE_Y - 1) / BLOCK_SIZE_Y, SPEED_CLASS_COUNT);
			compare_sign_templates<<<matchBlocks, BS>>>(imgSmall, outputWidth,
				h_minx, h_miny, boxWidth, boxHeight, deviceTemplates, deviceMatchCounts);
			cudaDeviceSynchronize();
			unsigned int matchCounts[SPEED_CLASS_COUNT * 3] = {};
			cudaMemcpy(matchCounts, deviceMatchCounts, sizeof(matchCounts), cudaMemcpyDeviceToHost);

			int bestIndex = -1;
			float bestScore = -1.0f, secondScore = -1.0f;
			for (int i = 0; i < SPEED_CLASS_COUNT; ++i) {
				unsigned int intersection = matchCounts[i * 3];
				unsigned int liveBlack = matchCounts[i * 3 + 1];
				unsigned int referenceBlack = matchCounts[i * 3 + 2];
				unsigned int denominator = liveBlack + referenceBlack;
				float score = denominator ? (2.0f * intersection / denominator) : 0.0f;
				if (score > bestScore) {
					secondScore = bestScore;
					bestScore = score;
					bestIndex = i;
				} else if (score > secondScore) {
					secondScore = score;
				}
			}

			// Require a strong match and some separation from the runner-up, then
			// confirm it across two frames before changing the displayed value.
			if (frameCount % 20 == 0) {
				printf("match index=%d speed=%d score=%.3f runner_up=%.3f\n",
					bestIndex, bestIndex >= 0 ? SPEED_VALUES[bestIndex] : -1,
					bestScore, secondScore);
			}
			if (bestIndex >= 0 && bestScore >= 0.60f &&  //adjust how certain does the program need to be 
				(bestScore - secondScore) >= 0.005f) { //adjust how different the 2 best scores need to be
				int candidate = SPEED_VALUES[bestIndex];
				if (candidate == pendingSpeed) ++pendingFrames;
				else { pendingSpeed = candidate; pendingFrames = 1; }
				if (pendingFrames >= 2) {  //adjust how long does the recognition need to be certain
					if (recognizedSpeed != candidate) {
						printf("Vitesse reconnue : %d km/h (confiance %.0f%%), secondBestScore : %.0f%% \n",
							candidate, bestScore * 100.0f, secondScore);
					}
					recognizedSpeed = candidate;
					recognizedScore = bestScore;
				}
			} else {
				pendingSpeed = -1;
				pendingFrames = 0;
			}
		} else {
			pendingSpeed = -1;
			pendingFrames = 0;
		}

        if (frameCount % 20 == 0) {
            int w = (h_maxx >= h_minx) ? (h_maxx - h_minx + 1) : 0;
            int h = (h_maxy >= h_miny) ? (h_maxy - h_miny + 1) : 0;
            float ratio = (h > 0) ? ((float)w / (float)h) : 0.0f;
            float fill = (w > 0 && h > 0) ? ((float)h_nbRed / (float)(w * h)) : 0.0f;
            printf("box=[%d,%d,%d,%d] w=%d h=%d red=%d ratio=%.2f fill=%.2f circle=%d\n",
                   h_minx, h_miny, h_maxx, h_maxy, w, h, h_nbRed, ratio, fill, (int)h_circle);
        }

        draw_bounding_box<<<blocks, BS>>>(imgSmall, outputWidth, outputHeight, h_minx - 5, h_miny - 5, h_maxx + 5, h_maxy + 5, h_circle);
        cudaDeviceSynchronize();
  
  
        frameCount++; // Increment frame count
		std::chrono::system_clock::time_point stopTime = std::chrono::system_clock::now(); 

        // Timekeeping
        if (frameCount % 20 == 0) {			
            //fpsCount = (1000.0 / std::chrono::duration_cast<std::chrono::milliseconds>(stopTime - startTime).count());
        }
		if (recognizedSpeed >= 0)
			sprintf(str, "Limite : %d km/h (%.0f%%)", recognizedSpeed, recognizedScore * 100.0f);
		else
			sprintf(str, "Limite : --");

        // Display FPS overlay text

        font->OverlayText(imgSmall, outputWidth, outputHeight,
                        str, 5, 5 + (font->GetSize() + 5), 
                        make_float4(255,255,255,255), make_float4(0,0,0,100));

	
        // Render the processed frame to the output window
        if (output != NULL) {
            output->Render(imgSmall, outputWidth, outputHeight);
            if (!output->IsStreaming())  // Stop if the user closes the window
                break;
        }


    }

    // Cleanup resources
    SAFE_DELETE(input);
    SAFE_DELETE(output);
    cudaFree(deviceMatchCounts);
    cudaFree(deviceTemplates);
    cudaFree(imgSmall);
    
    return 0;
}
