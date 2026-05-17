use nokhwa::{Camera, pixel_format::RgbFormat, utils::RequestedFormat};
use opencv::{core::{self, CV_8UC1, CV_8UC2, Mat, Mat_AUTO_STEP, MatExprTraitConst, MatTraitConst, Point, Point2f, Scalar, Vec4i, VecN, Vector}, highgui, imgproc::{self, ContourApproximationModes, LINE_8, LineTypes, RetrievalModes, ThresholdTypes, draw_contours, find_contours, find_contours_def, find_contours_link_runs_1, rectangle}, videoio::CAP_PROP_WHITE_BALANCE_BLUE_U};

fn main() {
    // let format = RequestedFormat::new::<RgbFormat>(nokhwa::utils::RequestedFormatType::Closest(
    //     CameraFormat::new(Resolution::new(640, 480)), FrameFormat::RAWRGB, 30),
    // ));

    let format = RequestedFormat::new::<RgbFormat>(nokhwa::utils::RequestedFormatType::AbsoluteHighestFrameRate);

    let mut camera = Camera::new(nokhwa::utils::CameraIndex::Index(0), format).unwrap();
    // let mut camera = Camera::with_backend(CameraIndex::Index(0), format, nokhwa::utils::ApiBackend::AVFoundation).unwrap();
    camera.open_stream().unwrap();

    highgui::named_window("input", highgui::WINDOW_AUTOSIZE).unwrap();
    // highgui::named_window("red", highgui::WINDOW_KEEPRATIO).unwrap();
    // highgui::named_window("green", highgui::WINDOW_KEEPRATIO).unwrap();
    // highgui::named_window("blue", highgui::WINDOW_KEEPRATIO).unwrap();
    

    // println!("{:?}", camera.frame_format());
    // return;
    loop {
        let frame = camera.frame().unwrap();
        let rgb = frame.buffer();

        let rgb_mat = unsafe { Mat::new_rows_cols_with_data_unsafe(
            720,
            1280,
            CV_8UC2,
            rgb.as_ptr() as *mut std::ffi::c_void,
            Mat_AUTO_STEP)
        }.unwrap();
        
        let mut bgr_mat = Mat::default();
        imgproc::cvt_color(
            &rgb_mat,
            &mut bgr_mat,
            imgproc::COLOR_YUV2BGR_YUY2,
            0,
            opencv::core::AlgorithmHint::ALGO_HINT_DEFAULT
        ).unwrap();
        
        highgui::imshow("input", &bgr_mat).unwrap();

        let mut channels = Vector::<Mat>::new();
        core::split(&bgr_mat, &mut channels).unwrap();

        let red = channels.get(2).unwrap();
        let green = channels.get(1).unwrap();
        let blue = channels.get(0).unwrap();

        // let red = (bgr_mat.clone() - VecN::new(255.0, 255.0, 0.0, 0.0)).into_result().unwrap().to_mat().unwrap();
        // let green = (bgr_mat.clone() - VecN::new(255.0, 0.0, 255.0, 0.0)).into_result().unwrap().to_mat().unwrap();
        // let blue = (bgr_mat.clone() - VecN::new(0.0, 255.0, 255.0, 0.0)).into_result().unwrap().to_mat().unwrap();
        // highgui::imshow("red", &red).unwrap();

        // highgui::resize_window("red", 640, 360).unwrap();
        // highgui::imshow("green", &green).unwrap();
        // highgui::resize_window("green", 640, 360).unwrap();
        // highgui::imshow("blue", &blue).unwrap();
        // highgui::resize_window("blue", 640, 360).unwrap();

        let mut out = ((red*1.0 - green*1.0 - blue*1.0) * 1.0).into_result().unwrap().to_mat().unwrap();
        // let mut out = (bgr_mat.clone() * 10.0).into_result().unwrap().to_mat().unwrap();

        imgproc::threshold(
            &out.clone(),
            &mut out,
            40.0,
            255.0,
            ThresholdTypes::THRESH_BINARY.into()
        ).unwrap();


        // imgproc::cvt_color(&out.clone(), &mut out, CV_8UC1, 0, core::AlgorithmHint::ALGO_HINT_DEFAULT).unwrap();

        // out = (out + bgr_mat).into_result().unwrap().to_mat().unwrap();

        let mut contours: Vector<Vector<Point>> = Vector::new();
        find_contours(&out, &mut contours,
            RetrievalModes::RETR_TREE.into(),
            ContourApproximationModes::CHAIN_APPROX_NONE.into(),
            core::Point_ { x: 0, y: 0 }
        ).unwrap();

        highgui::imshow("threshold", &out).unwrap();

        let mut bounding_boxes: Vec<(i32, i32, i32, i32)> = Vec::new();
        let hierarchy: Vec4i = Vec4i::new(1, 1, 1, 1);
        let color = Scalar::new(0.0, 255.0, 0.0, 255.0);
        for i in 0..contours.len() {
            if contours.get(i).unwrap().len() > 200 {
                draw_contours(&mut bgr_mat, &contours, i as i32, color, 2, LINE_8, &hierarchy, 0, core::Point_ { x: 0, y: 0 }).unwrap();

                let mut lowest_x = 1280;
                let mut highest_x = 0;
                let mut lowest_y = 720;
                let mut highest_y = 0;
                for point in contours.get(i).unwrap() {
                    if point.x < lowest_x { lowest_x = point.x; }
                    else if point.x > highest_x {highest_x = point.x; }
                    if point.y < lowest_y { lowest_y = point.y; }
                    else if point.y > highest_y { highest_y = point.y; }
                }
                bounding_boxes.push((lowest_x, highest_y, lowest_y, highest_x));
            }
        }

        for bound in bounding_boxes {
            rectangle(&mut bgr_mat, core::Rect_ { x: bound.0, y: bound.2, width: bound.3 - bound.0, height: bound.1 - bound.2 }, VecN::new(0.0, 255.0, 0.0, 255.0), 1, LINE_8, 0).unwrap();
        }

        highgui::imshow("output", &bgr_mat).unwrap();
        
        if highgui::wait_key(1).unwrap() == b'q' as i32 {break;}
    }
}
